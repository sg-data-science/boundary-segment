"""
add_spatial_index.py

Add a spatial index to each GeoPackage layer that does not have one.

A GeoPackage without a spatial index has to be read in full to find the features
in an area. OS NGD downloads come without one, so reading the part of a national
extract near one area takes minutes per layer instead of seconds. The index is
built once and kept in the file; layers that already have one are left alone, so
running this again costs almost nothing.

The index is the standard GeoPackage R-tree. It adds to the file's size but does
not change the features.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from osgeo import gdal

gdal.UseExceptions()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def parse_arguments(args=None):
    """Set up and parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Add a spatial index to each GeoPackage layer that has none."
    )
    parser.add_argument(
        "paths",
        type=Path,
        nargs="+",
        help="GeoPackage files, or folders searched (with subfolders) for them.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only report which layers have no spatial index; change nothing. Exits "
        "with 1 if any are missing.",
    )
    return parser.parse_args(args)


def find_geopackages(paths):
    """The GeoPackage files given, and those in the folders given."""
    found = []
    for path in paths:
        if path.is_dir():
            found.extend(sorted(path.rglob("*.gpkg")))
        elif path.suffix.lower() == ".gpkg" and path.exists():
            found.append(path)
        else:
            raise FileNotFoundError(f"Not a GeoPackage or folder: {path}")
    if not found:
        raise FileNotFoundError(f"No GeoPackages in {', '.join(map(str, paths))}")
    return found


def query(ds, sql):
    """First value of an SQL query run by GDAL (which provides the GeoPackage
    functions, such as HasSpatialIndex, that plain SQLite does not)."""
    result = ds.ExecuteSQL(sql)
    try:
        feature = result.GetNextFeature() if result is not None else None
        return feature.GetField(0) if feature is not None else None
    finally:
        if result is not None:
            ds.ReleaseResultSet(result)


def layers_without_index(path):
    """(table, geometry column) of each spatial layer in the file with no index."""
    ds = gdal.OpenEx(str(path), gdal.OF_VECTOR | gdal.OF_READONLY)
    try:
        tables = ds.ExecuteSQL(
            "SELECT table_name, column_name FROM gpkg_geometry_columns"
        )
        layers = [(f.GetField(0), f.GetField(1)) for f in tables]
        ds.ReleaseResultSet(tables)
        return [
            (table, column)
            for table, column in layers
            if not query(ds, f"SELECT HasSpatialIndex('{table}', '{column}')")
        ]
    finally:
        ds = None


def add_index(path, table, column):
    """Build the R-tree index of one layer."""
    started = time.time()
    ds = gdal.OpenEx(str(path), gdal.OF_VECTOR | gdal.OF_UPDATE)
    try:
        query(ds, f"SELECT CreateSpatialIndex('{table}', '{column}')")
        if not query(ds, f"SELECT HasSpatialIndex('{table}', '{column}')"):
            raise RuntimeError(f"GDAL did not create the spatial index of {table}")
    finally:
        ds = None
    logging.info(f"Indexed {table} in {path} ({time.time() - started:.0f} s)")


def main(args):
    """Index every layer without a spatial index, or report them (--check-only)."""
    missing = [
        (path, table, column)
        for path in find_geopackages(args.paths)
        for table, column in layers_without_index(path)
    ]
    if not missing:
        logging.info("Every layer already has a spatial index.")
        return 0
    for path, table, column in missing:
        logging.info(f"No spatial index: {table} in {path}")
    if args.check_only:
        return 1
    logging.info(
        f"Adding {len(missing)} spatial index(es). Large layers take several "
        "minutes each; this is only needed once."
    )
    for path, table, column in missing:
        add_index(path, table, column)
    return 0


if __name__ == "__main__":
    sys.exit(main(parse_arguments()))
