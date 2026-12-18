"""
run_pipeline.py

A wrapper script to run the full Land Parcel Boundary Segmentation pipeline.
Reads configuration from a YAML file and executes the underlying tools.

Each run writes its outputs to outputs/predictions/<run_id>/, where run_id is
<timestamp>_<area>. That folder is kept by the cleanup step and holds what is
needed to compare runs or to rebuild the area's training set later: both
predictions, their evaluations, the parcel review list, a copy of the config, the
chip ignore list and chip metrics, the training loss plot and a summary.json.
"""

import argparse
import csv
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pyogrio
import yaml

# Configure basic logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# run every script with the interpreter running this wrapper, so conda / venv
# environments do not pick up a different Python
PYTHON = sys.executable

# the OS NGD layers unet/parcel_review.py reads from data.os_dir, each as
# <os_dir>/<name>/<name>.gpkg or <os_dir>/<name>.gpkg; keep in step with that script
OS_LAYERS = (
    "str_fts_fieldboundary",
    "str_fts_structureline",
    "trn_fts_roadtrackorpath",
    "wtr_fts_water",
    "bld_fts_building",
    "str_fts_structure",
)

# each delete on the mounted data drive waits on a round trip, so deleting in
# parallel is several times quicker than shutil.rmtree
DELETE_THREADS = 16


def load_config(config_path: str) -> dict:
    """Load the YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        logger.error(f"Configuration file not found: {path}")
        sys.exit(1)
    with open(path, "r") as f:
        return yaml.safe_load(f)


def run_command(cmd_list: list, step_name: str) -> None:
    """Run a command via subprocess and stop the pipeline if it fails.

    Args:
        cmd_list:    Command and arguments to run.
        step_name:   Human-readable label used in log messages.
    """
    cmd_str_list = [str(arg) for arg in cmd_list]
    logger.info(f"--- Running {step_name} ---")
    logger.debug(f"Command: {' '.join(cmd_str_list)}")

    try:
        subprocess.run(cmd_str_list, check=True, text=True)
        logger.info(f"--- {step_name} completed successfully ---\n")
    except subprocess.CalledProcessError as e:
        logger.error(f"Step '{step_name}' failed with exit code {e.returncode}.")
        sys.exit(1)


def require_output(path: Path, step_name: str) -> None:
    """Stop the pipeline if a step did not write the file the next step needs."""
    if not path.exists():
        logger.error(f"Step '{step_name}' did not produce expected output: {path}")
        sys.exit(1)


def remove_tree(path: Path) -> None:
    """Delete a folder and everything in it, deleting the files in parallel."""
    files = [Path(root) / name for root, _, names in os.walk(path) for name in names]
    with ThreadPoolExecutor(max_workers=DELETE_THREADS) as pool:
        list(pool.map(lambda f: f.unlink(missing_ok=True), files))
    shutil.rmtree(path)


def file_record(path: Path) -> dict:
    """Path, size and SHA-256 of an input file, so a run records which version it used."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def ignore_reasons(ignore_csv: Path) -> dict:
    """Count chips in chips_ignore.csv by removal reason (a chip can have several)."""
    counts = Counter()
    with open(ignore_csv, newline="") as f:
        for row in csv.DictReader(f):
            for reason in (row.get("remove_condition") or "").split(" | "):
                counts[reason.strip() or "unspecified"] += 1
    return dict(counts)


def check_parcel_inputs(parcels_gpkg, prediction_mask, national_parcels) -> list:
    """Work out which parcel inputs Stage 0 must create, or stop if it cannot.

    An existing parcels or mask file is used as is and must contain features. A
    missing one is created from the national dataset, which must then be found.

    Returns:
        The missing files, for Stage 0 to create (empty if none are missing).
    """
    missing = []
    for path in (parcels_gpkg, prediction_mask):
        if path is None:
            continue
        if not path.exists():
            missing.append(path)
        elif pyogrio.read_info(path)["features"] == 0:
            logger.error(f"{path} contains no features. Delete it to rebuild it.")
            sys.exit(1)

    if missing and national_parcels is None:
        logger.error(
            f"Not found: {', '.join(map(str, missing))}. Set "
            "data.national_parcels_dataset in the config to create them, or "
            "supply them yourself."
        )
        sys.exit(1)
    if missing and not national_parcels.exists():
        logger.error(
            f"Not found: {', '.join(map(str, missing))}, and the national parcels "
            f"dataset needed to create them was not found either: {national_parcels}"
        )
        sys.exit(1)
    return missing


def check_review_inputs(os_dir, hard_features):
    """Check the parcel review's OS inputs before the run starts, so a bad path
    does not stop the pipeline after training.

    Returns:
        The hard features to use: None without OS data, as they only apply with it.
    """
    if os_dir is None:
        logger.info("No data.os_dir: the parcel review will use the predictions only.")
        return None
    if not os_dir.is_dir():
        logger.error(f"data.os_dir is not a folder: {os_dir}")
        sys.exit(1)
    missing = [
        name
        for name in OS_LAYERS
        if not (os_dir / name / f"{name}.gpkg").exists()
        and not (os_dir / f"{name}.gpkg").exists()
    ]
    if missing:
        logger.error(f"OS layers not found in {os_dir}: {', '.join(missing)}")
        sys.exit(1)
    if hard_features is not None and not hard_features.exists():
        logger.error(f"data.hard_features not found: {hard_features}")
        sys.exit(1)
    return hard_features


def evaluate_command(
    pred_gpkg,
    parcels_gpkg,
    chips_dir,
    buffer_dist,
    output_gpkg,
    metrics_json,
    prediction_mask,
):
    """Build a line_evaluate.py command with explicit output paths."""
    cmd = [
        PYTHON,
        "unet/line_evaluate.py",
        "--pred-gpkg",
        pred_gpkg,
        "--parcels",
        parcels_gpkg,
        "--chip-dir",
        chips_dir,
        "--buffer-dist",
        buffer_dist,
        "--output-gpkg",
        output_gpkg,
        "--metrics-json",
        metrics_json,
    ]
    if prediction_mask:
        cmd.extend(["--prediction-mask", prediction_mask])
    return cmd


def main():
    parser = argparse.ArgumentParser(
        description="Run the full boundary segmentation pipeline."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="pipeline_config.yaml",
        help="Path to the YAML configuration file.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    started = datetime.now()

    # ------------------------------------------------------------------
    # Resolve all paths up-front so every step has consistent references
    # ------------------------------------------------------------------
    base_input = Path(config["data"]["base_input_dir"])
    area_name = config["data"]["area_name"]
    raw_img_dir = base_input / config["data"]["raw_image_dir"]
    parcels_gpkg = base_input / config["data"]["parcels_gpkg"]

    mask_val = config["data"].get("prediction_mask_gpkg")
    prediction_mask = base_input / mask_val if mask_val else None

    national_val = config["data"].get("national_parcels_dataset")
    national_parcels = base_input / national_val if national_val else None
    aerial_extent_gpkg = base_input / f"{area_name}_aerial_extent.gpkg"

    # OS NGD for the parcel review; without it the review uses the predictions only
    os_val = config["data"].get("os_dir")
    os_dir = base_input / os_val if os_val else None
    hard_val = config["data"].get("hard_features")
    hard_features = base_input / hard_val if hard_val else None

    # Intermediate paths derived from the README directory structure
    tiff_crs_dir = raw_img_dir / "tiff_with_crs"
    vrt_path = tiff_crs_dir / "apgb_imgs.vrt"
    chips_dir = tiff_crs_dir / "chips"
    masks_dir = chips_dir / "masks"
    dataset_output_dir = base_input / "images" / area_name
    dataset_dir = dataset_output_dir / "dataset"
    chips_index_gpkg = chips_dir / "chips_index.gpkg"
    chips_metrics_gpkg = chips_dir / "chips_index_metrics.gpkg"

    base_model_path = Path(config["models"]["base_model"])

    # Buffers: the filter buffer scores chips for removal from training; the
    # report buffer is the business rule used for the metrics in summary.json.
    # A config with the old single 'buffer_dist' key uses it as the filter buffer.
    p_line_eval = config["parameters"].get("line_evaluate", {})
    filter_buffer = p_line_eval.get(
        "filter_buffer_dist", p_line_eval.get("buffer_dist", 3.0)
    )
    report_buffer = p_line_eval.get("report_buffer_dist", 8.0)

    # Every file passed between steps is named here, up front, so no step has to
    # guess which file the previous one wrote. All of a run's outputs except the
    # model go in one run folder.
    run_id = f"{started.strftime('%Y%m%d_%H%M%S')}_{area_name}"
    run_dir = Path("outputs/predictions") / run_id
    fine_tuned_desc = config["models"]["fine_tuned_desc"]
    arch = config["parameters"]["train"]["arch"]
    base_pred_gpkg = run_dir / f"{run_id}_base_boundaries.gpkg"
    filter_eval_gpkg = run_dir / f"{run_id}_base_filter_result_compare.gpkg"
    base_eval_gpkg = run_dir / f"{run_id}_base_result_compare.gpkg"
    fine_tuned_model_path = Path("models") / f"{run_id}_{fine_tuned_desc}_{arch}.pth"
    final_pred_gpkg = run_dir / f"{run_id}_{fine_tuned_desc}_boundaries.gpkg"
    final_eval_gpkg = run_dir / f"{run_id}_{fine_tuned_desc}_result_compare.gpkg"
    filter_metrics_json = run_dir / "metrics_base_filter.json"
    base_metrics_json = run_dir / "metrics_base.json"
    final_metrics_json = run_dir / "metrics_fine_tuned.json"
    parcel_review_gpkg = run_dir / f"{run_id}_parcel_review.gpkg"
    parcel_review_json = run_dir / "parcel_review.json"

    # check the parcel inputs before anything is written, so a bad config does
    # not leave an empty run folder behind
    parcels_to_create = check_parcel_inputs(
        parcels_gpkg, prediction_mask, national_parcels
    )
    hard_features = check_review_inputs(os_dir, hard_features)

    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy(args.config, run_dir / "pipeline_config.yaml")
    logger.info(f"Starting pipeline for area: {area_name}")
    logger.info(f"Run folder: {run_dir}")

    # ==========================================
    # Stage 0: Parcel Pre-processing
    # Creates whichever of the area's parcels and prediction mask do not exist,
    # from the national dataset. Existing files are used as they are, so earlier
    # areas' hand-made inputs are kept.

    if parcels_to_create:
        p_pre = config["parameters"].get("preprocess_parcels", {})
        cmd_step0 = [
            PYTHON,
            "utils/preprocess_parcels.py",
            "--img-dir",
            raw_img_dir,
            "--national-parcels",
            national_parcels,
            "--output-extent",
            aerial_extent_gpkg,
        ]
        if parcels_gpkg in parcels_to_create:
            cmd_step0.extend(["--output-parcels", parcels_gpkg])
        if prediction_mask in parcels_to_create:
            cmd_step0.extend(["--output-mask", prediction_mask])
        if "mask_threshold_ha" in p_pre:
            cmd_step0.extend(["--mask-threshold-ha", p_pre["mask_threshold_ha"]])
        if "mask_buffer" in p_pre:
            cmd_step0.extend(["--mask-buffer", p_pre["mask_buffer"]])
        if "crs" in config["parameters"].get("assign_crs", {}):
            cmd_step0.extend(["--crs", config["parameters"]["assign_crs"]["crs"]])
        step = "Step 0: Pre-process Parcels and Prediction Mask"
        run_command(cmd_step0, step)
        for path in parcels_to_create:
            require_output(path, step)
    else:
        logger.info(
            "Parcels and prediction mask already exist, skipping pre-processing"
        )

    # Step 0b: spatial index for the OS data, which the parcel review (Step 12)
    # reads only near this area. Done here, not before Step 12, so a file that
    # cannot be indexed stops the run before training. Each layer is indexed
    # once and kept indexed, so later runs skip this
    if os_dir:
        cmd_step0b = [PYTHON, "utils/add_spatial_index.py", os_dir]
        run_command(cmd_step0b, "Step 0b: Spatial Index for OS Data")

    # ==========================================
    # Stage 1: Data Preparation (Steps 1–4)

    # Step 1: Assign CRS and convert JPEGs to GeoTIFFs
    assign_crs_params = config["parameters"].get("assign_crs", {})
    cmd_step1 = [PYTHON, "utils/assign_crs_to_images.py", "--img-dir", raw_img_dir]
    if "crs" in assign_crs_params:
        cmd_step1.extend(["--crs", assign_crs_params["crs"]])
    if prediction_mask:
        cmd_step1.extend(["--prediction-mask", prediction_mask])
    run_command(cmd_step1, "Step 1: Assign CRS")

    # Step 2: Create GDAL VRT mosaic
    cmd_step2 = [PYTHON, "utils/create_vrt.py", "--img-dir", tiff_crs_dir]
    run_command(cmd_step2, "Step 2: Create VRT")

    # Step 3: Chip image
    # --overwrite-output-dir is required so the pipeline can be re-run without
    # manual cleanup; without it chip_image.py exits immediately if chips/ exists.
    p_chip = config["parameters"]["chip_image"]
    cmd_step3 = [
        PYTHON,
        "utils/chip_image.py",
        "--vrt",
        vrt_path,
        "--chip-size",
        p_chip["chip_size"],
        "--chip-offset",
        p_chip["chip_offset"],
        "--resampling-factor",
        p_chip["resampling_factor"],
        "--overwrite-output-dir",
    ]
    if prediction_mask:
        cmd_step3.extend(["--prediction-mask", prediction_mask])
    run_command(cmd_step3, "Step 3: Chip Image")

    # Step 4: Create binary mask TIFFs from land parcel polygons
    cmd_step4 = [
        PYTHON,
        "unet/create_masks.py",
        "--chip-dir",
        chips_dir,
        "--parcels",
        parcels_gpkg,
    ]
    run_command(cmd_step4, "Step 4: Create Masks")

    # ==========================================
    # Stage 2: Preliminary Dataset Split

    # chip_metrics.py (Step 9) requires background_only_check.csv, which is
    # produced by split_dataset_train_test.py / rschip.DatasetSplitter.  Run
    # an initial split now so that file exists.
    # The split is re-run after Step 10
    # with the updated chips_ignore.csv to produce the clean training dataset.

    cmd_step5_prelim = [
        PYTHON,
        "unet/split_dataset_train_test.py",
        "--chip-dir",
        chips_dir,
        "--mask-dir",
        masks_dir,
        "--output-dir",
        dataset_output_dir,
    ]
    run_command(cmd_step5_prelim, "Step 5 (Preliminary): Initial Dataset Split")

    # ==========================================
    # Stage 3: Initial Prediction & Filtering (Steps 7–10)

    # Step 7 (Initial): Predict with the pre-trained base model.
    cmd_step7_init = [
        PYTHON,
        "unet/predict.py",
        "--chip-dir",
        chips_dir,
        "--model",
        base_model_path,
        "--num-workers",
        8,
        "--output-dir",
        run_dir,
        "--output-gpkg",
        base_pred_gpkg,
    ]
    if prediction_mask:
        cmd_step7_init.extend(["--prediction-mask", prediction_mask])
    run_command(cmd_step7_init, "Step 7 (Initial): Predict with Base Model")
    require_output(base_pred_gpkg, "Step 7 (Initial): Predict with Base Model")

    # Step 8: Line Evaluate at the filter buffer, for chip filtering
    step = f"Step 8: Line Evaluate ({filter_buffer} m, for chip filtering)"
    run_command(
        evaluate_command(
            base_pred_gpkg,
            parcels_gpkg,
            chips_dir,
            filter_buffer,
            filter_eval_gpkg,
            filter_metrics_json,
            prediction_mask,
        ),
        step,
    )
    require_output(filter_eval_gpkg, step)

    # Step 8b: the base model has never seen this area, so this is its
    # out-of-sample score at the business-rule buffer
    step = f"Step 8b: Line Evaluate ({report_buffer} m, base model, out-of-sample)"
    run_command(
        evaluate_command(
            base_pred_gpkg,
            parcels_gpkg,
            chips_dir,
            report_buffer,
            base_eval_gpkg,
            base_metrics_json,
            prediction_mask,
        ),
        step,
    )
    require_output(base_metrics_json, step)

    # Step 9: Chip Metrics
    # --line-comparison: the TP/FP/FN comparison GPKG from line_evaluate
    # --mask-dir: directory containing background_only_check.csv
    # --output-gpkg: explicit path so Step 10 can locate it reliably
    cmd_step9 = [
        PYTHON,
        "unet/chip_metrics.py",
        "--line-comparison",
        filter_eval_gpkg,
        "--chips-index",
        chips_index_gpkg,
        "--mask-dir",
        masks_dir,
        "--output-gpkg",
        chips_metrics_gpkg,
        "--dataset-dir",
        dataset_dir,
    ]
    run_command(cmd_step9, "Step 9: Calculate Chip Metrics")

    # Step 10: Filter Training Chips — updates chips_ignore.csv
    p_filter = config["parameters"]["filter_chips"]
    cmd_step10 = [
        PYTHON,
        "unet/filter_training_chips.py",
        "--input-gpkg",
        chips_metrics_gpkg,
        "--chip-dir",
        chips_dir,
        "--min-training-length",
        p_filter["min_training_length"],
        "--recall-min",
        p_filter["recall_min"],
        "--min-precision",
        p_filter["min_precision"],
    ]
    # optional random cap on the chips that pass the filter, for large areas
    max_dataset_chips = p_filter.get("max_dataset_chips")
    sample_seed = p_filter.get("sample_seed", 42)
    if max_dataset_chips:
        cmd_step10.extend(
            [
                "--max-dataset-chips",
                max_dataset_chips,
                "--mask-dir",
                masks_dir,
                "--seed",
                sample_seed,
            ]
        )
    run_command(cmd_step10, "Step 10: Filter Training Chips")

    # keep the ignore list and chip metrics with the run: together with the
    # config they define this area's training set, and cleanup deletes chips/
    ignore_csv = chips_dir / "chips_ignore.csv"
    require_output(ignore_csv, "Step 10: Filter Training Chips")
    shutil.copy(ignore_csv, run_dir / "chips_ignore.csv")
    shutil.copy(chips_metrics_gpkg, run_dir / "chips_index_metrics.gpkg")
    # the chip footprints let compare_runs.py measure seams after cleanup
    shutil.copy(chips_index_gpkg, run_dir / "chips_index.gpkg")

    # ==========================================
    # Stage 4: Fine Prediction

    # Remove the preliminary dataset split so the final split can recreate it
    if dataset_dir.exists():
        remove_tree(dataset_dir)

    # Step 5 (Final): Re-run dataset split now that chips_ignore.csv has been
    # updated by Step 10 — this produces the clean training dataset.
    cmd_step5_final = [
        PYTHON,
        "unet/split_dataset_train_test.py",
        "--chip-dir",
        chips_dir,
        "--mask-dir",
        masks_dir,
        "--output-dir",
        dataset_output_dir,
    ]
    run_command(cmd_step5_final, "Step 5 (Final): Create Cleaned Split Dataset")
    dataset_counts = {
        split: len(list((dataset_dir / "images" / split).glob("*.tif")))
        for split in ("train", "val", "test")
    }

    # Step 6: Train fine-tuned model.
    # --resume loads the base model weights as the starting point, implementing
    # the fine-tuning described in the README.
    p_train = config["parameters"]["train"]
    cmd_step6 = [
        PYTHON,
        "unet/train.py",
        "--dataset-dir",
        dataset_dir,
        "--arch",
        p_train["arch"],
        "--encoder",
        p_train["encoder"],
        "--loss-method",
        p_train["loss_method"],
        "--epochs",
        p_train["epochs"],
        "--batch-size",
        p_train["batch_size"],
        "--lr",
        p_train["lr"],
        "--model-path",
        fine_tuned_model_path,
        "--resume",
        base_model_path,
    ]
    if "early_stop_patience" in p_train:
        cmd_step6.extend(["--early-stop-patience", p_train["early_stop_patience"]])
    run_command(cmd_step6, "Step 6: Train Fine-Tuned Model")
    require_output(fine_tuned_model_path, "Step 6: Train Fine-Tuned Model")
    logger.info(f"Using fine-tuned model for final prediction: {fine_tuned_model_path}")
    loss_plot = fine_tuned_model_path.with_name(
        f"{fine_tuned_model_path.stem}_loss.png"
    )
    if loss_plot.exists():
        shutil.copy(loss_plot, run_dir / loss_plot.name)

    # Step 7 (Final): Predict with the fine-tuned model.
    cmd_step7_final = [
        PYTHON,
        "unet/predict.py",
        "--chip-dir",
        chips_dir,
        "--model",
        fine_tuned_model_path,
        "--num-workers",
        8,
        "--output-dir",
        run_dir,
        "--output-gpkg",
        final_pred_gpkg,
    ]
    if prediction_mask:
        cmd_step7_final.extend(["--prediction-mask", prediction_mask])
    run_command(cmd_step7_final, "Step 7 (Final): Predict with Fine-Tuned Model")
    require_output(final_pred_gpkg, "Step 7 (Final): Predict with Fine-Tuned Model")
    logger.info(f"Final predictions: {final_pred_gpkg}")

    # Step 11: the fine-tuned model was trained on these labels, so this score
    # is in-sample; compare runs on the base model's out-of-sample score
    step = f"Step 11: Line Evaluate ({report_buffer} m, fine-tuned model, in-sample)"
    run_command(
        evaluate_command(
            final_pred_gpkg,
            parcels_gpkg,
            chips_dir,
            report_buffer,
            final_eval_gpkg,
            final_metrics_json,
            prediction_mask,
        ),
        step,
    )
    require_output(final_metrics_json, step)

    # ==========================================
    # Stage 5: Parcel review list

    # Step 12: rank the parcels for review from the final lines at the report
    # buffer, with the OS tool's flags and review categories when OS data is set
    step = "Step 12: Parcel Review" + ("" if os_dir else " (predictions only)")
    cmd_step12 = [
        PYTHON,
        "unet/parcel_review.py",
        "--line-comparison",
        final_eval_gpkg,
        "--parcels",
        parcels_gpkg,
        "--buffer-dist",
        report_buffer,
        "--output-gpkg",
        parcel_review_gpkg,
        "--summary-json",
        parcel_review_json,
    ]
    if prediction_mask:
        cmd_step12.extend(["--prediction-mask", prediction_mask])
    if os_dir:
        cmd_step12.extend(["--os-dir", os_dir])
    if hard_features:
        cmd_step12.extend(["--hard-features", hard_features])
    run_command(cmd_step12, step)
    require_output(parcel_review_json, step)
    logger.info(f"Parcel review list: {parcel_review_gpkg}")

    # ==========================================
    # Stage 6: Run summary

    summary = {
        "run_id": run_id,
        "area": area_name,
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "config": str(args.config),
        "inputs": {
            "parcels": file_record(parcels_gpkg),
            "prediction_mask": (
                file_record(prediction_mask) if prediction_mask else None
            ),
            "raw_image_dir": str(raw_img_dir),
            "national_parcels_dataset": (
                str(national_parcels) if national_parcels else None
            ),
            "created_by_preprocessing": [str(p) for p in parcels_to_create],
            "os_dir": str(os_dir) if os_dir else None,
            "hard_features": str(hard_features) if hard_features else None,
        },
        "models": {
            "base": str(base_model_path),
            "fine_tuned": str(fine_tuned_model_path),
        },
        "chips": {
            "ignored_by_reason": ignore_reasons(run_dir / "chips_ignore.csv"),
            "dataset": dataset_counts,
            "max_dataset_chips": max_dataset_chips or None,
            "sample_seed": sample_seed if max_dataset_chips else None,
        },
        "metrics": {
            "base_out_of_sample": json.loads(base_metrics_json.read_text()),
            "fine_tuned_in_sample": json.loads(final_metrics_json.read_text()),
            "base_at_filter_buffer": json.loads(filter_metrics_json.read_text()),
        },
        "parcel_review": json.loads(parcel_review_json.read_text()),
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    base_m = summary["metrics"]["base_out_of_sample"]
    fine_m = summary["metrics"]["fine_tuned_in_sample"]
    logger.info(
        f"At {report_buffer} m: base (out-of-sample) P {base_m['precision']:.3f} "
        f"R {base_m['recall']:.3f} F1 {base_m['f1']:.3f}; fine-tuned (in-sample) "
        f"P {fine_m['precision']:.3f} R {fine_m['recall']:.3f} F1 {fine_m['f1']:.3f}"
    )
    logger.info(f"Run summary: {summary_path}")

    # ==========================================
    # Stage 7: Cleanup

    if not config["pipeline_settings"].get("preserve_intermediate_files", True):
        logger.info("Cleaning up intermediate files...")

        # Remove the GeoTIFFs, VRT, chips, and masks tree, plus the dataset split.
        # The original JPEG source files under raw_img_dir are intentionally kept,
        # and the run folder keeps what is needed to rebuild the training set.
        paths_to_remove = [
            tiff_crs_dir,  # contains tiffs, VRT, chips/, and masks/
            dataset_dir,  # contains the train/val/test split
        ]

        for p in paths_to_remove:
            if p.exists() and p.is_dir():
                logger.info(f"Removing directory: {p}")
                remove_tree(p)

        logger.info(f"Cleanup complete. Run outputs remain in {run_dir}")
    else:
        logger.info("Intermediate files preserved.")

    logger.info("Pipeline Execution Complete!")


if __name__ == "__main__":
    main()
