"""Rank parcels for review by how far their mapped boundaries disagree with the predicted lines.

Reads the TP/FP/FN lines written by line_evaluate.py, so the parcel signals add up
to the same lengths as the run's metrics, and a reviewer sees the lines behind each
score. One row per parcel, with two signals:
- missed edge: the length and share of the parcel boundary that is FN;
- interior lines: the length of FP line inside the parcel, more than --buffer-dist
  from its boundary.

A third, offset edge, is the part of the missed edge that has an FP line within
--offset-dist: a likely moved or mis-mapped boundary. It is reported, not scored. TP
lines are not used: they lie on the mapped boundaries, so the TP edge next to a
missed edge, or either side of a short gap, would count as an offset.

The score is max(missed_frac / --missed-frac-flag, interior_m / --interior-m-flag),
and a parcel is flagged when it is above 1. It is a ranking, not a probability: it has
not been calibrated against parcels known to have changed.

Review categories. With --os-dir, the folder of
OS NGD extracts used by the Land Mapping Team's change detection tool, each parcel
also gets:
- the OS tool's own Part 1 flags, so the review reads against the list the team
  already works from: os_step1 (an OS line inside the parcel, more than
  --buffer-dist from its edge), os_step2 (part of its outline more than
  --buffer-dist from any OS line) and os_tool_flag (either), with the length
  behind each step (os_step1_m, os_step2_m) and the lines themselves in two more
  layers, os_lines_inside_parcels (Step 1) and parcel_edges_no_os_line (Step 2);
- a category from the lines predicted from the aerial photograph and whether OS
  has a line there, using the two thresholds above:
  A. new boundary: over --interior-m-flag of predicted line inside the parcel is
     in OS;
  B. boundary gone: over --missed-frac-flag of the parcel edge is neither
     predicted nor in OS;
  C. new boundary, aerial photograph prediction only: over --interior-m-flag of
     predicted line inside the parcel is not in OS. Low confidence;
  D. OS tool flag not supported by model prediction: the OS tool flags the parcel
     and none of A, B or C applies.
A piece of line is in OS when an OS field boundary or structure line, or the edge
of an OS road, track, water, building or structure polygon, is within
--buffer-dist of it. A piece along an LPIS hard feature is already mapped in LPIS
and counts towards no category. With --woodland, neither does a piece in woodland
(trees on both sides). The rank follows the categories in the
order A, B, C, D. A second layer, review_lines, has the labelled pieces with their
meaning, so a reviewer can see what puts a parcel in its category.
"""

import argparse
import json
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

IN_SCOPE = "in scope"
OUTSIDE_MASK = "outside mask"
TOO_LARGE = "too large"

# metres; FN lines are pieces of the mapped boundaries, so they lie on the parcel
# edges up to floating point error
EDGE_TOLERANCE = 0.5

# what lies within --buffer-dist of an FN or FP line, from the reference layers
OS_BOUNDARY = "os boundary"
BUILT_OBSTRUCTION = "built obstruction"
OS_FEATURE = "os feature"
HARD_FEATURE = "hard feature"
WOODLAND = "woodland"
NOTHING = "nothing"
BUILT_OBSTRUCTION_DESC = "Built Obstruction"
# A line is "in OS" when an OS field boundary, structure line, or road, track,
# water, building or structure polygon edge is within --buffer-dist. A predicted
# line along an LPIS hard feature is already mapped in LPIS, so that comes first.
# Woodland applies only where nothing else does: a line along a wood edge that OS
# has is still in OS.
FN_PRIORITY = [OS_BOUNDARY, BUILT_OBSTRUCTION, OS_FEATURE, HARD_FEATURE, WOODLAND]
FP_PRIORITY = [HARD_FEATURE, OS_BOUNDARY, BUILT_OBSTRUCTION, OS_FEATURE, WOODLAND]
# metres; the woodland blocks are cut into squares this size, so that labelling and
# overlay work on small polygons rather than one forest-sized one
WOODLAND_TILE = 1000.0
# segments per quarter circle in the woodland buffers
WOODLAND_QUAD_SEGS = 4
MISSED_COLS = {
    "missed_os_m": [OS_BOUNDARY, BUILT_OBSTRUCTION, OS_FEATURE],
    "missed_hard_feature_m": [HARD_FEATURE],
    "missed_woodland_m": [WOODLAND],
    "missed_nothing_m": [NOTHING],
}
INTERIOR_COLS = {
    "interior_os_boundary_m": [OS_BOUNDARY],
    "interior_built_obstruction_m": [BUILT_OBSTRUCTION],
    "interior_os_feature_m": [OS_FEATURE],
    "interior_hard_feature_m": [HARD_FEATURE],
    "interior_woodland_m": [WOODLAND],
    "interior_nothing_m": [NOTHING],
}
# review categories, in rank order; {m} and {frac} are --interior-m-flag and
# --missed-frac-flag
CATEGORIES = {
    "A": "New boundary: over {m} m of line inside the parcel is predicted from the "
    "aerial photograph and is in OS",
    "B": "Boundary gone: over {frac} of the parcel edge is neither predicted from "
    "the aerial photograph, nor in OS",
    "C": "New boundary, aerial photograph prediction only: over {m} m of line inside "
    "the parcel is predicted from the aerial photograph but is not in OS. Low "
    "confidence: often a drain, track, wet ground or a line just inside the edge",
    "D": "OS tool flag not supported by model prediction: the OS change detection "
    "tool flags this "
    "parcel, but the prediction from the aerial photograph shows no new boundary "
    "over {m} m and no missing edge over {frac}",
}
# what each labelled piece in review_lines means, and the category it counts towards
LINE_MEANINGS = {
    ("FN", NOTHING): ("parcel edge: not predicted, not in OS", "B"),
    ("FN", OS_BOUNDARY): ("parcel edge: not predicted, in OS", ""),
    ("FN", BUILT_OBSTRUCTION): ("parcel edge: not predicted, in OS", ""),
    ("FN", OS_FEATURE): ("parcel edge: not predicted, in OS", ""),
    ("FN", HARD_FEATURE): ("parcel edge: not predicted, LPIS hard feature", ""),
    ("FN", WOODLAND): ("parcel edge: not predicted, in woodland", ""),
    ("FP", OS_BOUNDARY): ("extra line: predicted, in OS", "A"),
    ("FP", BUILT_OBSTRUCTION): ("extra line: predicted, in OS", "A"),
    ("FP", OS_FEATURE): ("extra line: predicted, in OS", "A"),
    ("FP", HARD_FEATURE): ("extra line: predicted, LPIS hard feature", ""),
    ("FP", WOODLAND): ("extra line: predicted, in woodland", ""),
    ("FP", NOTHING): ("extra line: predicted, not in OS", "C"),
}
# OS NGD layers read from --os-dir, as <dir>/<name>/<name>.gpkg or <dir>/<name>.gpkg
OS_LINE_LAYERS = ("str_fts_fieldboundary", "str_fts_structureline")
OS_POLYGON_LAYERS = (
    "trn_fts_roadtrackorpath",
    "wtr_fts_water",
    "bld_fts_building",
    "str_fts_structure",
)
# metres between the points that test the OS tool's Step 2 (any gap in the outline)
OS_TOOL_STEP = 1.0
# parcels per batch in the Step 2 test, to bound memory
OS_TOOL_CHUNK = 1000
# metres; parcel outline this close to the prediction mask's edge is where the
# parcels were clipped to the photography, and is left out of the OS tool's Step 2
CLIP_TOLERANCE = 1.0
# the OS tool's pieces of line: what each piece is, and the layer it is written to
OS_STEP1 = "Step 1: OS line inside the parcel"
OS_STEP2 = "Step 2: parcel edge away from any OS line"
OS_TOOL_LAYERS = {
    OS_STEP1: "os_lines_inside_parcels",
    OS_STEP2: "parcel_edges_no_os_line",
}
# metres between the points that label the lines
LABEL_STEP = 2.0
# metres; the reference layers are read within this distance of the prediction
# mask and of the parcels in scope, so a national extract can be used as is
REFERENCE_MARGIN = 100.0


def parse_arguments(args=None):
    """Set up and parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Score and rank parcels for review from the TP/FP/FN lines of "
        "line_evaluate.py."
    )
    parser.add_argument(
        "--line-comparison",
        type=Path,
        required=True,
        help="TP/FP/FN lines GPKG from line_evaluate.py (<prediction>_result_compare"
        ".gpkg), made with the same parcels.",
    )
    parser.add_argument(
        "--parcels", type=Path, required=True, help="Land parcel polygons GPKG."
    )
    parser.add_argument(
        "--prediction-mask",
        type=Path,
        default=None,
        help="Optional prediction mask GPKG. Parcels with less than --min-mask-frac of "
        "their area inside it are kept in the output but not scored.",
    )
    parser.add_argument(
        "--output-gpkg",
        type=Path,
        default=None,
        help="Output GPKG. Default: the line comparison's name with _result_compare "
        "replaced by _parcel_review. An existing file is replaced.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to also write the parcel counts as JSON.",
    )
    parser.add_argument(
        "--buffer-dist",
        type=float,
        default=8.0,
        help="Metres; the buffer the line comparison was made with. FP lines within "
        "it of the parcel boundary are not counted as interior lines. Default: 8.0 "
        "(the business rule).",
    )
    parser.add_argument(
        "--offset-dist",
        type=float,
        default=30.0,
        help="Metres; a missed edge with an FP line within this distance is "
        "counted as an offset edge. Default: 30.0.",
    )
    parser.add_argument(
        "--min-mask-frac",
        type=float,
        default=0.9,
        help="Share of a parcel's area that must be inside the prediction mask for it "
        "to be scored. Default: 0.9.",
    )
    parser.add_argument(
        "--max-parcel-area",
        type=float,
        default=5e5,
        help="Parcels larger than this (CRS units, m²) are not scored, as in "
        "line_evaluate.py. Default: 5e5 (50 ha).",
    )
    parser.add_argument(
        "--missed-frac-flag",
        type=float,
        default=0.25,
        help="Share of missed edge that on its own gives a score of 1. Default: 0.25.",
    )
    parser.add_argument(
        "--interior-m-flag",
        type=float,
        default=50.0,
        help="Metres of interior line that on their own give a score of 1. "
        "Default: 50.0.",
    )
    parser.add_argument(
        "--os-dir",
        type=Path,
        default=None,
        help="Optional folder of OS NGD extracts for the area, as used by the Land "
        "Mapping Team's change detection tool: "
        + ", ".join(OS_LINE_LAYERS + OS_POLYGON_LAYERS)
        + ". Each is read from "
        "<dir>/<name>/<name>.gpkg or <dir>/<name>.gpkg. They can cover a wider area: "
        "only features near the prediction mask and the parcels in scope are read. "
        "With it, every parcel gets the OS tool's flags and a review category (A to D).",
    )
    parser.add_argument(
        "--hard-features",
        type=Path,
        default=None,
        help="Optional LPIS hard features (roads, water, buildings). A line along "
        "one is already mapped in LPIS and counts towards no category. Needs "
        "--os-dir.",
    )
    parser.add_argument(
        "--woodland",
        type=Path,
        nargs="+",
        default=None,
        help="Optional woodland polygon GPKGs, e.g. a predicted woodland layer, or OS "
        "NGD lnd_fts_land (its tree cover is used). Off by default: no reliable "
        "woodland map is available yet. Missed edge and lines inside "
        "the woodland, with nothing in OS or LPIS hard features, are labelled "
        "woodland and do not count towards the categories. The polygons are dissolved into blocks "
        "first (see --woodland-gap and --woodland-side). Each parcel's woodland_frac "
        "(share of its area in the blocks) is added.",
    )
    parser.add_argument(
        "--woodland-gap",
        type=float,
        default=10.0,
        help="Metres; the woodland polygons are buffered by this, dissolved and "
        "shrunk back, so gaps up to twice it wide (rides, tracks and firebreaks "
        "between stands) are inside the block. Default: 10.0.",
    )
    parser.add_argument(
        "--woodland-side",
        type=float,
        default=5.0,
        help="Metres; a line is labelled woodland where the woodland block is on "
        "both sides of it, tested this far out at right angles. A parcel boundary "
        "crossing a wood or belt, or inside it, is hidden by the trees; one along a "
        "wood's outer edge has open ground on one side, follows a visible edge and "
        "still counts. Default: 5.0.",
    )
    parser.add_argument(
        "--detail",
        action="store_true",
        help="With --os-dir, also write the analysis columns: the score and flag of "
        "the predictions alone, and the missed edge and interior line split by what "
        "lies along them.",
    )
    return parser.parse_args(args)


def mask_fractions(geoms, mask_geom):
    """Share of each geometry's area inside the mask.

    Parcels wholly inside the mask's interior are given 1 without intersecting
    them with it, which is slow for a detailed mask.
    """
    shapely.prepare(mask_geom)
    fracs = np.ones(len(geoms))
    partial = ~shapely.contains_properly(mask_geom, geoms)
    areas = shapely.area(geoms[partial])
    inside = shapely.area(shapely.intersection(geoms[partial], mask_geom))
    fracs[partial] = np.divide(
        inside, areas, out=np.zeros_like(inside), where=areas > 0
    )
    return fracs


class LineSets:
    """FN and FP lines, each with a spatial index."""

    def __init__(self, comparison):
        result = comparison["pred_result"]
        geoms = comparison.geometry.values.to_numpy()
        self.fn = geoms[(result == "FN").to_numpy()]
        self.fp = geoms[(result == "FP").to_numpy()]
        self.fn_tree = shapely.STRtree(self.fn)
        self.fp_tree = shapely.STRtree(self.fp)


def length_within(geom, tree, distance, step=1.0):
    """Length of a line geometry within distance of any geometry in tree.

    Measured from points every `step` metres along it, each standing for the
    length round it. Buffering the long merged prediction lines instead is far
    slower.
    """
    parts = shapely.get_parts(geom)
    parts = parts[shapely.length(parts) > 0]
    if len(parts) == 0:
        return 0.0
    points, weights = [], []
    for part in parts:
        n = max(1, int(np.ceil(part.length / step)))
        dists = (np.arange(n) + 0.5) * part.length / n
        points.append(shapely.line_interpolate_point(part, dists))
        weights.append(np.full(n, part.length / n))
    points = np.concatenate(points)
    weights = np.concatenate(weights)
    hit = np.unique(tree.query(points, predicate="dwithin", distance=distance)[0])
    return float(weights[hit].sum())


def polygon_edges(gdf, desc_column):
    """Edges of the polygons in a GeoDataFrame, as an array of line geometries,
    and each one's value of desc_column ("" where there is no such column)."""
    parts, i = shapely.get_parts(
        shapely.make_valid(gdf.geometry.values.to_numpy()), return_index=True
    )
    parts, j = shapely.get_parts(parts, return_index=True)  # make_valid collections
    i = i[j]
    keep = shapely.get_type_id(parts) == 3
    if desc_column in gdf.columns:
        desc = gdf[desc_column].fillna("").astype(str).to_numpy()[i[keep]]
    else:
        desc = np.full(int(keep.sum()), "", dtype=object)
    return shapely.boundary(parts[keep]), desc.astype(object)


class References:
    """OS and hard-feature lines that explain FN and FP lines, by class."""

    def __init__(
        self,
        os_lines=None,
        os_polygons=None,
        hard_features=None,
        woodland=None,
        woodland_gap=10.0,
        woodland_side=5.0,
    ):
        self.trees = {}
        self.descriptions = {}
        if os_lines is not None:
            geoms = os_lines.geometry.values.to_numpy()
            if "description" in os_lines.columns:
                desc = os_lines["description"].fillna("").astype(str).to_numpy()
            else:
                desc = np.full(len(os_lines), "", dtype=object)
            bo = desc == BUILT_OBSTRUCTION_DESC
            self._add(OS_BOUNDARY, geoms[~bo], desc[~bo])
            self._add(BUILT_OBSTRUCTION, geoms[bo], desc[bo])
        if os_polygons is not None:
            self._add(OS_FEATURE, *polygon_edges(os_polygons, "description"))
        if hard_features is not None:
            self._add(HARD_FEATURE, *polygon_edges(hard_features, "FEATURE_CO"))
        self.woodland = None
        if woodland is not None and len(woodland):
            self.woodland = woodland_blocks(woodland, woodland_gap)
            shapely.prepare(self.woodland)
            self._add(WOODLAND, self.woodland, None)
        self.woodland_side = woodland_side

    def os_tool_flags(self, geoms, buffer_dist, clip_edge=None):
        """The OS change detection tool's Part 1 tests for each parcel, and the
        lines behind them.

        Step 1: any OS line (field boundary or structure line), of any length,
        inside the parcel's -buffer_dist buffer. Step 2: any part of the parcel's
        own outline more than buffer_dist from an OS line, tested at points every
        OS_TOOL_STEP metres along it. A parcel is flagged by a step when its length
        is above 0. Outline within CLIP_TOLERANCE of `clip_edge` (the prediction
        mask's boundary) is skipped: the parcels are clipped to the photography's
        extent, so an outline there is a cut, not a boundary, and no OS line follows
        it.

        Returns the Step 1 and Step 2 lengths per parcel, and a GeoDataFrame of the
        pieces: the OS lines inside the core (Step 1) and the runs of outline away
        from OS lines (Step 2), with `parcel` (index into geoms), `step`,
        `os_description` and `length_m`.
        """
        classes = [c for c in (OS_BOUNDARY, BUILT_OBSTRUCTION) if c in self.trees]
        n = len(geoms)
        step1 = np.zeros(n)
        step2 = np.zeros(n)
        pieces = [
            gpd.GeoDataFrame(
                {"parcel": [], "step": [], "os_description": [], "length_m": []},
                geometry=[],
            )
        ]
        if not classes:
            return step1, step2, pieces[0]
        if clip_edge is not None:
            shapely.prepare(clip_edge)
        cores = shapely.buffer(geoms, -buffer_dist)
        for cls in classes:
            i, j = self.trees[cls].query(cores, predicate="intersects")
            inner = shapely.intersection(self.trees[cls].geometries[j], cores[i])
            # single lines only: an intersection can also hold points
            parts, k = shapely.get_parts(inner, return_index=True)
            parts, k2 = shapely.get_parts(parts, return_index=True)
            k = k[k2]
            keep = np.isin(shapely.get_type_id(parts), [1, 2])
            parts, k = parts[keep], k[keep]
            length = shapely.length(parts)
            pieces.append(
                gpd.GeoDataFrame(
                    {
                        "parcel": i[k],
                        "step": OS_STEP1,
                        "os_description": self.descriptions[cls][j[k]],
                        "length_m": length.round(1),
                    },
                    geometry=parts,
                )
            )
        # Step 1 length: the OS lines inside each core, merged, so a field boundary
        # and a structure line on the same spot count once
        step1_lines = pd.concat(pieces[1:], ignore_index=True)
        for k, group in step1_lines.groupby("parcel").geometry:
            step1[int(k)] = shapely.union_all(group.values).length
        for lo in tqdm(range(0, n, OS_TOOL_CHUNK), desc="OS tool step 2"):
            rings = shapely.boundary(geoms[lo : lo + OS_TOOL_CHUNK])
            pts, w, src, part, start, end = sample_lines(rings, OS_TOOL_STEP)
            near = np.zeros(len(pts), bool)
            for cls in classes:
                hit = self.trees[cls].query(
                    pts, predicate="dwithin", distance=buffer_dist
                )
                near[hit[0]] = True
            if clip_edge is not None:
                near |= shapely.dwithin(clip_edge, pts, CLIP_TOLERANCE)
            step2[lo : lo + len(rings)] = np.bincount(
                src[~near], weights=w[~near], minlength=len(rings)
            )
            # runs of outline away from OS lines, labelled by their parcel (-1 near)
            label = np.where(near, -1, lo + src)
            no_desc = np.full(len(pts), "", dtype=object)
            runs = labelled_pieces("", label, no_desc, part, start, end, w)
            runs = runs[runs["explanation"] >= 0]
            pieces.append(
                gpd.GeoDataFrame(
                    {
                        "parcel": runs["explanation"].to_numpy(dtype=int),
                        "step": OS_STEP2,
                        "os_description": "",
                        "length_m": runs["length_m"].to_numpy(),
                    },
                    geometry=runs.geometry.values,
                )
            )
        return step1, step2, pd.concat(pieces[1:], ignore_index=True)

    def _add(self, cls, geoms, desc):
        if len(geoms):
            self.trees[cls] = shapely.STRtree(geoms)
            self.descriptions[cls] = desc

    def inside(self, cls, points):
        """Whether each point is inside one of the class's polygons."""
        src, tgt = self.trees[cls].query(points)
        hit = shapely.contains_xy(
            self.trees[cls].geometries[tgt],
            shapely.get_x(points[src]),
            shapely.get_y(points[src]),
        )
        out = np.zeros(len(points), bool)
        out[src[hit]] = True
        return out

    def in_woodland(self, points, start, end):
        """Whether each point has woodland on both sides of its line: inside a
        block itself and at --woodland-side out either way at right angles."""
        normal, _ = unit_normals(points, start, end)
        xy = shapely.get_coordinates(points)
        result = self.inside(WOODLAND, points)
        for sign in (1, -1):
            probe = shapely.points(xy + sign * normal * self.woodland_side)
            result &= self.inside(WOODLAND, probe)
        return result

    def label(self, points, priority, distance, start=None, end=None):
        """Class of each point: the first class in priority with a line within
        distance, else NOTHING. Also the OS description of the line found.
        Woodland needs the start and end of the piece each point stands for, to
        test both sides of the line."""
        labels = np.full(len(points), NOTHING, dtype=object)
        desc = np.full(len(points), "", dtype=object)
        for cls in reversed(priority):
            if cls not in self.trees:
                continue
            if cls == WOODLAND:
                src = np.flatnonzero(self.in_woodland(points, start, end))
                tgt = np.zeros(len(src), int)
            else:
                src, tgt = self.trees[cls].query(
                    points, predicate="dwithin", distance=distance
                )
            labels[src] = cls
            d = self.descriptions[cls]
            desc[src] = d[tgt] if d is not None else ""
        return labels, desc

    def woodland_frac(self, geoms):
        """Share of each polygon's area inside the woodland blocks (0 without
        them)."""
        frac = np.zeros(len(geoms))
        if self.woodland is None or len(geoms) == 0:
            return frac
        i, j = self.trees[WOODLAND].query(geoms, predicate="intersects")
        overlap = shapely.area(shapely.intersection(geoms[i], self.woodland[j]))
        area = shapely.area(geoms)
        np.divide(
            np.bincount(i, weights=overlap, minlength=len(geoms)),
            area,
            out=frac,
            where=area > 0,
        )
        return np.clip(frac, 0.0, 1.0)


def woodland_blocks(woodland, gap):
    """Woodland dissolved into blocks, as an array of polygons.

    The polygons are buffered by `gap`, dissolved and shrunk back by `gap` (a
    morphological closing), so rides, tracks and firebreaks up to twice `gap` wide
    between stands are inside a block, and touching or ragged predicted polygons
    merge. The blocks are cut into WOODLAND_TILE squares.
    """
    parts = shapely.get_parts(
        shapely.get_parts(shapely.make_valid(woodland.geometry.values.to_numpy()))
    )
    parts = parts[shapely.get_type_id(parts) == 3]
    grown = shapely.buffer(parts, gap, quad_segs=WOODLAND_QUAD_SEGS)
    merged = shapely.get_parts(shapely.union_all(grown))
    blocks = shapely.buffer(merged, -gap, quad_segs=WOODLAND_QUAD_SEGS)
    return tile_polygons(blocks)


def tile_polygons(geoms):
    """Polygons cut into WOODLAND_TILE squares, as an array of polygons."""
    geoms = geoms[~shapely.is_empty(geoms)]
    if len(geoms) == 0:
        return geoms
    x0, y0, x1, y1 = shapely.total_bounds(geoms)
    xs = np.arange(np.floor(x0 / WOODLAND_TILE), np.ceil(x1 / WOODLAND_TILE))
    ys = np.arange(np.floor(y0 / WOODLAND_TILE), np.ceil(y1 / WOODLAND_TILE))
    gx, gy = (a.ravel() * WOODLAND_TILE for a in np.meshgrid(xs, ys))
    cells = shapely.box(gx, gy, gx + WOODLAND_TILE, gy + WOODLAND_TILE)
    i, j = shapely.STRtree(geoms).query(cells, predicate="intersects")
    pieces = shapely.get_parts(
        shapely.get_parts(shapely.intersection(geoms[j], cells[i]))
    )
    return pieces[(shapely.get_type_id(pieces) == 3) & ~shapely.is_empty(pieces)]


def sample_lines(geoms, step):
    """Points at even spacing of at most `step` along line geometries.

    Returns the points, the length each stands for, the index of the source
    geometry, the index of the line part, and the start and end of the piece
    each point stands for (for tangents and for redrawing labelled pieces).
    """
    parts, src = shapely.get_parts(geoms, return_index=True)
    lengths = shapely.length(parts)
    keep = lengths > 0
    parts, src, lengths = parts[keep], src[keep], lengths[keep]
    n = np.maximum(np.ceil(lengths / step).astype(int), 1)
    part = np.repeat(np.arange(len(parts)), n)
    pos = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    weight = lengths[part] / n[part]
    dist = (pos + 0.5) * weight
    line = parts[part]
    points = shapely.line_interpolate_point(line, dist)
    start = shapely.line_interpolate_point(line, dist - weight / 2)
    end = shapely.line_interpolate_point(line, dist + weight / 2)
    return points, weight, src[part], part, start, end


def unit_normals(points, start, end):
    """Unit vectors at right angles to the line through each point, from the
    start and end of the piece it stands for; and whether the piece had a
    direction (zero vectors where not)."""
    d = shapely.get_coordinates(end) - shapely.get_coordinates(start)
    norm = np.hypot(d[:, 0], d[:, 1])
    ok = norm > 0
    d[ok] /= norm[ok, None]
    d[~ok] = 0.0
    return np.column_stack([-d[:, 1], d[:, 0]]), ok


def labelled_pieces(kind, labels, desc, part, start, end, weight, counted=None):
    """Redraw runs of equally labelled points along a line part as line pieces.

    `counted` (optional, per point) also splits the runs, and is kept per piece:
    whether the piece counts towards a parcel's signals.
    """
    if counted is None:
        counted = np.ones(len(labels), bool)
    if len(labels) == 0:
        return gpd.GeoDataFrame(
            {"pred_result": [], "explanation": [], "os_description": [], "counted": []},
            geometry=[],
        )
    new = np.r_[
        True,
        (part[1:] != part[:-1])
        | (labels[1:] != labels[:-1])
        | (counted[1:] != counted[:-1]),
    ]
    run = np.cumsum(new) - 1
    coords = np.stack(
        [shapely.get_coordinates(start), shapely.get_coordinates(end)], axis=1
    ).reshape(-1, 2)
    geoms = shapely.remove_repeated_points(
        shapely.linestrings(coords, indices=np.repeat(run, 2))
    )
    first = np.flatnonzero(new)
    return gpd.GeoDataFrame(
        {
            "pred_result": kind,
            "explanation": labels[first],
            "os_description": desc[first],
            "length_m": np.bincount(run, weights=weight).round(1),
            "counted": counted[first],
        },
        geometry=geoms,
    )


def explain_lines(geoms, in_scope, lines, refs, args):
    """Split each in-scope parcel's missed edge and interior line by what lies
    near them, and return the labelled FN and FP pieces for display.

    Returns ({column: lengths per in-scope parcel}, pieces GeoDataFrame). The
    lengths are shares of the sampled points, to be scaled to the exact
    missed_edge_m and interior_m.
    """
    scope_geoms = geoms[in_scope]
    n = len(scope_geoms)
    lengths, pieces = {}, []

    # missed edge: FN points on the parcel outline
    pts, w, _, part, start, end = sample_lines(lines.fn, LABEL_STEP)
    labels, desc = refs.label(pts, FN_PRIORITY, args.buffer_dist, start, end)
    tree = shapely.STRtree(shapely.boundary(scope_geoms))
    pi, pj = tree.query(pts, predicate="dwithin", distance=EDGE_TOLERANCE)
    pair_labels = labels[pi]
    for col, classes in MISSED_COLS.items():
        sel = np.isin(pair_labels, classes)
        lengths[col] = np.bincount(pj, weights=w[pi] * sel, minlength=n)
    lengths["_missed_total"] = np.bincount(pj, weights=w[pi], minlength=n)
    on_edge = np.zeros(len(pts), bool)
    on_edge[pi] = True
    pieces.append(labelled_pieces("FN", labels, desc, part, start, end, w, on_edge))

    # interior line: FP points inside the parcel, beyond the buffer from its edge
    pts, w, _, part, start, end = sample_lines(lines.fp, LABEL_STEP)
    labels, desc = refs.label(pts, FP_PRIORITY, args.buffer_dist, start, end)
    tree = shapely.STRtree(shapely.buffer(scope_geoms, -args.buffer_dist))
    pi, pj = tree.query(pts, predicate="within")
    for col, classes in INTERIOR_COLS.items():
        sel = np.isin(labels[pi], classes)
        lengths[col] = np.bincount(pj, weights=w[pi] * sel, minlength=n)
    lengths["_interior_total"] = np.bincount(pj, weights=w[pi], minlength=n)
    inside = np.zeros(len(pts), bool)
    inside[pi] = True
    pieces.append(labelled_pieces("FP", labels, desc, part, start, end, w, inside))

    pieces = pd.concat(pieces, ignore_index=True)
    keys = list(zip(pieces["pred_result"], pieces["explanation"]))
    pieces["meaning"] = [LINE_MEANINGS.get(k, ("", ""))[0] for k in keys]
    pieces["category"] = [LINE_MEANINGS.get(k, ("", ""))[1] for k in keys]
    # only pieces on a scored parcel's edge, or inside its core, count towards it
    pieces.loc[~pieces["counted"].astype(bool), "category"] = ""
    return lengths, pieces


def scale_to(shares, total_col, exact, fallback):
    """Scale sampled class lengths so they add up to the exact length. Where no
    point was sampled (very short lines), the exact length goes to `fallback`."""
    total = shares.pop(total_col)
    factor = np.divide(exact, total, out=np.zeros_like(exact), where=total > 0)
    out = {col: v * factor for col, v in shares.items()}
    out[fallback] = np.where(total > 0, out[fallback], exact)
    return out


def category_descriptions(args):
    """CATEGORIES with this run's thresholds filled in."""
    m, frac = f"{args.interior_m_flag:g}", f"{args.missed_frac_flag:.0%}"
    return {k: v.format(m=m, frac=frac) for k, v in CATEGORIES.items()}


def assign_categories(out, in_scope, args):
    """Review category per in-scope parcel (CATEGORIES), from the labelled
    signals and the OS tool's flags. The first that applies, in the order A, B,
    C, D, is the category; `signals` lists every one of A, B and C that applies.
    category_score orders the parcels within a category: A, B and C by their own
    signal, D by the OS tool's Step 1 or Step 2 evidence, and parcels with no
    category by their strongest signal.
    """
    edge = out["edge_m"]
    out["edge_gone_m"] = out["missed_nothing_m"]
    out["edge_gone_frac"] = (out["edge_gone_m"] / edge).where(edge > 0, 0.0).round(3)
    out.loc[~in_scope, "edge_gone_frac"] = np.nan
    out["new_line_os_m"] = (
        out["interior_os_boundary_m"]
        + out["interior_built_obstruction_m"]
        + out["interior_os_feature_m"]
    ).round(1)
    out["new_line_photo_m"] = out["interior_nothing_m"]
    parts = {
        "A": out["new_line_os_m"] / args.interior_m_flag,
        "B": out["edge_gone_frac"] / args.missed_frac_flag,
        "C": out["new_line_photo_m"] / args.interior_m_flag,
    }
    hits = {k: in_scope & (v > 1.0).to_numpy() for k, v in parts.items()}
    strongest = np.fmax(np.fmax(parts["A"], parts["B"]), parts["C"])
    os_flag = out["os_tool_flag"].fillna(False).to_numpy(dtype=bool)
    hits["D"] = in_scope & os_flag & ~(hits["A"] | hits["B"] | hits["C"])
    # D is ranked by the evidence behind the OS tool's flag, on the scales of A
    # and B: OS line inside the parcel, and share of the outline away from OS lines
    step2_frac = (out["os_step2_m"] / edge).where(edge > 0, 0.0)
    parts["D"] = np.fmax(
        out["os_step1_m"] / args.interior_m_flag, step2_frac / args.missed_frac_flag
    )

    out["category"] = ""
    out["category_score"] = np.nan
    for cat in reversed(CATEGORIES):  # the first category that applies wins
        out.loc[hits[cat], "category"] = cat
        out.loc[hits[cat], "category_score"] = parts[cat][hits[cat]]
    rest = in_scope & (out["category"] == "").to_numpy()
    # parcels with no category are ranked last, by their strongest signal
    out.loc[rest, "category_score"] = strongest[rest]
    out["category_description"] = (
        out["category"].map(category_descriptions(args)).fillna("")
    )
    letters = np.array(["A", "B", "C"])
    hit_matrix = np.column_stack([hits[k] for k in letters])
    out["signals"] = [", ".join(letters[row]) for row in hit_matrix]


def parcel_signals(parcel, lines, buffer_dist, offset_dist):
    """Edge, missed edge, offset edge and interior line lengths for one parcel."""
    boundary = parcel.boundary
    edge_m = boundary.length

    missed = None
    missed_m = 0.0
    idx = lines.fn_tree.query(boundary, predicate="dwithin", distance=EDGE_TOLERANCE)
    if len(idx):
        on_edge = boundary.buffer(EDGE_TOLERANCE, quad_segs=2)
        missed = shapely.union_all(lines.fn[idx]).intersection(on_edge)
        missed_m = min(missed.length, edge_m)

    offset_m = 0.0
    if missed_m > 0:
        offset_m = min(length_within(missed, lines.fp_tree, offset_dist), missed_m)

    interior_m = 0.0
    core = parcel.buffer(-buffer_dist)
    if not core.is_empty:
        idx = lines.fp_tree.query(core, predicate="intersects")
        if len(idx):
            interior_m = shapely.union_all(lines.fp[idx]).intersection(core).length
    return edge_m, missed_m, offset_m, interior_m


def parcel_scope(parcels, args):
    """Area, share inside the prediction mask and scope of each parcel.

    A parcel is in scope, and scored, when at least --min-mask-frac of it is inside
    the mask and it is no larger than --max-parcel-area.
    """
    geoms = parcels.geometry.values.to_numpy()
    area = shapely.area(geoms)
    scope = pd.DataFrame(
        {"area_ha": area / 1e4, "mask_frac": 1.0, "scope": IN_SCOPE},
        index=parcels.index,
    )
    if args.mask_geom is not None:
        scope["mask_frac"] = mask_fractions(geoms, args.mask_geom)
    scope.loc[scope["mask_frac"] < args.min_mask_frac, "scope"] = OUTSIDE_MASK
    too_large = (scope["scope"] == IN_SCOPE) & (area > args.max_parcel_area)
    scope.loc[too_large, "scope"] = TOO_LARGE
    return scope


def score_parcels(parcels, scope, lines, args, refs=None):
    """Add the scope, signal, score and rank columns to a copy of the parcels.

    With reference layers (`refs`), also split the signals by what lies near the
    lines, add the OS tool's flags, put parcels in review categories and rank by
    category. Returns all the computed columns (output_columns picks those to
    write), the labelled FN/FP pieces and the lines behind the OS tool's flags
    (both None without references).
    """
    out = parcels.copy()
    geoms = out.geometry.values.to_numpy()
    out[list(scope.columns)] = scope
    in_scope = (out["scope"] == IN_SCOPE).to_numpy()

    rows = [
        parcel_signals(g, lines, args.buffer_dist, args.offset_dist)
        for g in tqdm(geoms[in_scope], desc="Scoring parcels")
    ]
    signals = np.array(rows, dtype=float).reshape(-1, 4)
    for i, col in enumerate(["edge_m", "missed_edge_m", "offset_edge_m", "interior_m"]):
        out[col] = np.nan
        out.loc[in_scope, col] = signals[:, i]
    edge = out["edge_m"]
    out["missed_frac"] = (out["missed_edge_m"] / edge).where(edge > 0, 0.0)
    out.loc[~in_scope, "missed_frac"] = np.nan

    missed_part = out["missed_frac"] / args.missed_frac_flag
    interior_part = out["interior_m"] / args.interior_m_flag
    out["score"] = np.fmax(missed_part, interior_part)
    out["flag"] = out["score"] > 1.0
    out["main_signal"] = ""
    out.loc[in_scope, "main_signal"] = np.where(
        missed_part[in_scope] >= interior_part[in_scope],
        "missed edge",
        "interior lines",
    )
    out.loc[in_scope & (out["score"] == 0), "main_signal"] = ""

    pieces = os_tool_lines = None
    if refs is not None:
        lengths, pieces = explain_lines(geoms, in_scope, lines, refs, args)
        missed = scale_to(
            {c: lengths[c] for c in [*MISSED_COLS, "_missed_total"]},
            "_missed_total",
            signals[:, 1],
            "missed_nothing_m",
        )
        interior = scale_to(
            {c: lengths[c] for c in [*INTERIOR_COLS, "_interior_total"]},
            "_interior_total",
            signals[:, 3],
            "interior_nothing_m",
        )
        for col, values in {**missed, **interior}.items():
            out[col] = np.nan
            out.loc[in_scope, col] = values.round(1)
        clip_edge = None
        if args.mask_geom is not None:
            clip_edge = shapely.boundary(args.mask_geom)
        step1_m, step2_m, os_tool_lines = refs.os_tool_flags(
            geoms[in_scope], args.buffer_dist, clip_edge
        )
        step1, step2 = step1_m > 0, step2_m > 0
        for col, values in [
            ("os_step1", step1),
            ("os_step2", step2),
            ("os_tool_flag", step1 | step2),
        ]:
            out[col] = pd.array([pd.NA] * len(out), dtype="boolean")
            out.loc[in_scope, col] = values
        for col, values in [("os_step1_m", step1_m), ("os_step2_m", step2_m)]:
            out[col] = np.nan
            out.loc[in_scope, col] = values.round(1)
        assign_categories(out, in_scope, args)
        if refs.woodland is not None:
            out["woodland_frac"] = refs.woodland_frac(geoms).round(3)
        # rank 1 is the parcel to review first: by category, then strength in it
        position = {cat: i for i, cat in enumerate(CATEGORIES)}
        order = (
            out[in_scope]
            .assign(_cat=out["category"].map(position).fillna(len(position)))
            .sort_values(["_cat", "category_score"], ascending=[True, False])
            .index
        )
    else:
        # rank 1 is the parcel to review first; ties go to the larger disagreement
        order = (
            out[in_scope]
            .assign(_total=out["missed_edge_m"] + out["interior_m"])
            .sort_values(["score", "_total"], ascending=False)
            .index
        )
    out["rank"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[order, "rank"] = np.arange(1, len(order) + 1)

    out["review_status"] = ""
    out["review_notes"] = ""
    if refs is not None:
        # tie each OS tool line to its parcel's rank and category
        row = out.index[in_scope][os_tool_lines.pop("parcel").to_numpy(dtype=int)]
        os_tool_lines.insert(0, "rank", out.loc[row, "rank"].to_numpy())
        os_tool_lines.insert(1, "category", out.loc[row, "category"].to_numpy())
    return out, pieces, os_tool_lines


def output_columns(out, parcel_columns, args, categories):
    """Columns to write: the parcel's own, then the review columns."""
    score_cols = [
        "score",
        "flag",
        "main_signal",
        "missed_frac",
        "missed_edge_m",
        "offset_edge_m",
        "interior_m",
    ]
    base = ["edge_m", "area_ha", "mask_frac", "scope", "review_status", "review_notes"]
    if categories:
        review = [
            "rank",
            "category",
            "category_description",
            "signals",
            "os_tool_flag",
            "os_step1",
            "os_step2",
            "os_step1_m",
            "os_step2_m",
            "edge_gone_m",
            "edge_gone_frac",
            "new_line_os_m",
            "new_line_photo_m",
        ]
        if "woodland_frac" in out.columns:
            review.append("woodland_frac")
        review += base
        if args.detail:
            review += ["category_score", *score_cols, *MISSED_COLS, *INTERIOR_COLS]
    else:
        review = ["rank", *score_cols, *base]
    rest = [c for c in parcel_columns if c != out.geometry.name]
    return rest + review + [out.geometry.name]


def summarise(scored, args):
    """Parcel counts by scope and flag, for logging and JSON."""
    in_scope = scored[scored["scope"] == IN_SCOPE]
    n_flag = int(in_scope["flag"].sum())
    return {
        "line_comparison": str(args.line_comparison),
        "parcels": str(args.parcels),
        "prediction_mask": str(args.prediction_mask) if args.prediction_mask else None,
        "buffer_dist": args.buffer_dist,
        "offset_dist": args.offset_dist,
        "min_mask_frac": args.min_mask_frac,
        "max_parcel_area": args.max_parcel_area,
        "missed_frac_flag": args.missed_frac_flag,
        "interior_m_flag": args.interior_m_flag,
        "parcels_total": len(scored),
        "parcels_by_scope": scored["scope"].value_counts().to_dict(),
        "in_scope": len(in_scope),
        "flagged": n_flag,
        "flag_rate": n_flag / len(in_scope) if len(in_scope) else None,
        "over_missed_frac_flag": int(
            (in_scope["missed_frac"] > args.missed_frac_flag).sum()
        ),
        "over_interior_m_flag": int(
            (in_scope["interior_m"] > args.interior_m_flag).sum()
        ),
        "with_offset_edge": int((in_scope["offset_edge_m"] > 0).sum()),
        **category_summary(in_scope, args),
    }


def category_summary(in_scope, args):
    """Category counts, OS tool flags and reference inputs, with --os-dir."""
    if "category" not in in_scope.columns:
        return {}
    counts = in_scope["category"].value_counts()
    os_flag = in_scope["os_tool_flag"].fillna(False).astype(bool)
    by_flag = pd.crosstab(in_scope["category"].replace("", "none"), os_flag)
    return {
        "os_dir": str(args.os_dir),
        "hard_features": str(args.hard_features) if args.hard_features else None,
        "woodland": [str(p) for p in args.woodland_paths],
        "woodland_gap": args.woodland_gap,
        "woodland_side": args.woodland_side,
        "os_tool_flagged": int(os_flag.sum()),
        "os_tool_step1": int(in_scope["os_step1"].fillna(False).astype(bool).sum()),
        "os_tool_step2": int(in_scope["os_step2"].fillna(False).astype(bool).sum()),
        "categories": {c: int(counts.get(c, 0)) for c in CATEGORIES},
        "no_category": int(counts.get("", 0)),
        "os_tool_flagged_by_category": {
            c: (
                int(by_flag.loc[c, True])
                if c in by_flag.index and True in by_flag
                else 0
            )
            for c in [*CATEGORIES, "none"]
        },
    }


def read_reference(path, crs, extent):
    """Read the features of a reference layer that intersect the extent (a
    GeoSeries), in the parcels' CRS.

    OS NGD GeoPackages hold extra non-spatial layers, so the layer named after the
    file is read when there is one.
    """
    if not path.exists():
        raise FileNotFoundError(f"Not found: {path}")
    layers = pyogrio.list_layers(path)[:, 0]
    layer = path.stem if path.stem in layers else None
    gdf = gpd.read_file(path, layer=layer, mask=extent)
    if gdf.crs is None:
        raise ValueError(f"{path} has no CRS.")
    gdf = gdf.to_crs(crs)
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()]
    logging.info(f"{len(gdf)} features from {path}")
    return gdf


def find_os_layer(os_dir, name):
    """Path of an OS NGD extract in the folder, or None."""
    for path in (os_dir / name / f"{name}.gpkg", os_dir / f"{name}.gpkg"):
        if path.exists():
            return path
    return None


def reference_extent(parcels, scope, args):
    """Where to read the reference layers: the prediction mask and the parcels in
    scope, buffered by REFERENCE_MARGIN.

    A parcel in scope can lie partly outside the mask, and the OS tool checks all
    of its outline, so the parcels are added to the mask. Only those not wholly
    inside it need adding.
    """
    in_scope = parcels.geometry[(scope["scope"] == IN_SCOPE).to_numpy()]
    parts = []
    if args.mask_geom is not None:
        parts.append(args.mask_geom.buffer(REFERENCE_MARGIN))
        in_scope = in_scope[(scope.loc[in_scope.index, "mask_frac"] < 1).to_numpy()]
    parts.extend(in_scope.buffer(REFERENCE_MARGIN, quad_segs=2))
    extent = shapely.union_all(parts)
    if extent.is_empty:
        raise ValueError("No parcels are in scope, so none can be scored.")
    # fewer vertices make the spatial filter faster; the margin absorbs the change
    extent = extent.simplify(REFERENCE_MARGIN / 10)
    return gpd.GeoSeries([extent], crs=parcels.crs)


def load_references(args, parcels, scope):
    """The reference layers from --os-dir (and the hard features and woodland),
    read within reference_extent, or None without --os-dir."""
    args.woodland_paths = []
    if args.os_dir is None:
        if args.hard_features or args.woodland:
            raise ValueError("--hard-features and --woodland need --os-dir.")
        return None
    if not args.os_dir.is_dir():
        raise FileNotFoundError(f"Not a folder: {args.os_dir}")
    found = {
        n: find_os_layer(args.os_dir, n) for n in OS_LINE_LAYERS + OS_POLYGON_LAYERS
    }
    missing = [n for n, path in found.items() if path is None]
    if missing:
        raise FileNotFoundError(f"Not in {args.os_dir}: {', '.join(missing)}")
    args.woodland_paths = args.woodland or []

    extent = reference_extent(parcels, scope, args)

    def read_all(paths):
        if not paths:
            return None
        return pd.concat(
            [read_reference(p, parcels.crs, extent) for p in paths], ignore_index=True
        )

    os_lines = read_all([found[n] for n in OS_LINE_LAYERS])
    os_polygons = read_all([found[n] for n in OS_POLYGON_LAYERS])
    hard = None
    if args.hard_features:
        hard = read_reference(args.hard_features, parcels.crs, extent)
    woodland = read_all(args.woodland_paths)
    if woodland is not None and "oslandcovertiera" in woodland.columns:
        # OS NGD land: keep the tree cover, whatever else the extract holds
        trees = woodland["oslandcovertiera"].fillna("").str.contains("Trees")
        woodland = woodland[trees]
        logging.info(f"{len(woodland)} OS land polygons with tree cover")
    return References(
        os_lines, os_polygons, hard, woodland, args.woodland_gap, args.woodland_side
    )


def check_not_reviewed(path):
    """Raise if an existing review layer has any review_status or review_notes
    filled in, so a rerun never replaces a reviewer's work."""
    layers = pyogrio.list_layers(path)[:, 0]
    if "parcel_review" not in layers:
        return
    cols = [
        c
        for c in ("review_status", "review_notes")
        if c in pyogrio.read_info(path, layer="parcel_review")["fields"]
    ]
    if not cols:
        return
    done = pyogrio.read_dataframe(
        path, layer="parcel_review", columns=cols, read_geometry=False
    )
    n = int((done.fillna("").astype(str) != "").any(axis=1).sum())
    if n:
        raise FileExistsError(
            f"{path} has {n} reviewed parcels (review_status or review_notes). "
            "Choose another --output-gpkg, or move the file first."
        )


def main(args):
    """Score the parcels and write the ranked review layer."""
    for path in (args.line_comparison, args.parcels, args.prediction_mask):
        if path is not None and not path.exists():
            raise FileNotFoundError(f"Not found: {path}")

    logging.info(f"Loading parcels from {args.parcels}...")
    parcels = gpd.read_file(args.parcels)
    if parcels.empty:
        raise ValueError(f"{args.parcels} contains no parcels.")
    crs = parcels.crs
    if crs is None:
        raise ValueError(f"{args.parcels} has no CRS.")
    parcels = parcels[~parcels.geometry.is_empty & parcels.geometry.notna()]

    logging.info(f"Loading TP/FP/FN lines from {args.line_comparison}...")
    comparison = gpd.read_file(args.line_comparison)
    if comparison.crs is None:
        raise ValueError(f"{args.line_comparison} has no CRS.")
    if "pred_result" not in comparison.columns:
        raise ValueError(
            f"{args.line_comparison} has no 'pred_result' column; is it the output "
            "of line_evaluate.py?"
        )
    comparison = comparison.to_crs(crs)
    comparison = comparison[~comparison.geometry.is_empty & comparison.geometry.notna()]
    lines = LineSets(comparison)
    logging.info(f"{len(lines.fn)} FN and {len(lines.fp)} FP lines.")

    args.mask_geom = None
    if args.prediction_mask is not None:
        mask = gpd.read_file(args.prediction_mask)
        if mask.empty:
            raise ValueError(f"{args.prediction_mask} contains no features.")
        args.mask_geom = mask.to_crs(crs).union_all()

    scope = parcel_scope(parcels, args)
    refs = load_references(args, parcels, scope)
    scored, pieces, os_tool_lines = score_parcels(parcels, scope, lines, args, refs)
    summary = summarise(scored, args)
    scored = scored[output_columns(scored, parcels.columns, args, refs is not None)]
    if summary["in_scope"] == 0:
        raise ValueError("No parcels are in scope, so none were scored.")

    stem = args.line_comparison.stem.removesuffix("_result_compare")
    out_gpkg = args.output_gpkg or (
        args.line_comparison.parent / f"{stem}_parcel_review.gpkg"
    )
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    if out_gpkg.exists():
        check_not_reviewed(out_gpkg)
        logging.info(f"Replacing {out_gpkg}")
        out_gpkg.unlink()
    scored.to_file(out_gpkg, layer="parcel_review", driver="GPKG")
    if pieces is not None:
        pieces.set_crs(crs).to_file(out_gpkg, layer="review_lines", driver="GPKG")
    if os_tool_lines is not None:
        os_tool_lines = os_tool_lines.set_crs(crs)
        for step, layer in OS_TOOL_LAYERS.items():
            part = os_tool_lines[os_tool_lines["step"] == step].drop(columns="step")
            if step == OS_STEP2:
                # a parcel edge, not an OS line, so there is no OS type
                part = part.drop(columns="os_description")
            part.to_file(out_gpkg, layer=layer, driver="GPKG")

    logging.info(
        f"{summary['in_scope']} of {summary['parcels_total']} parcels scored "
        f"({summary['parcels_by_scope']})."
    )
    if "categories" in summary:
        logging.info(
            f"OS tool flags {summary['os_tool_flagged']} in-scope parcels. Review "
            f"categories: {summary['categories']}, none {summary['no_category']}; "
            f"OS tool flags by category: {summary['os_tool_flagged_by_category']}. "
            "The rank follows the categories."
        )
    else:
        logging.info(
            f"Flagged {summary['flagged']} ({summary['flag_rate']:.0%}): "
            f"{summary['over_missed_frac_flag']} over {args.missed_frac_flag:.0%} "
            f"missed edge, {summary['over_interior_m_flag']} over "
            f"{args.interior_m_flag:g} m of interior lines."
        )
    logging.info(f"Parcel review layer written to {out_gpkg}")
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2))
        logging.info(f"Summary written to {args.summary_json}")


if __name__ == "__main__":
    main(parse_arguments())
