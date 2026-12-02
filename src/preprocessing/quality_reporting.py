# src/preprocessing/quality_reporting.py

from pathlib import Path
import sys
# add project path to python import system to import configs.py
project_path = str(Path().resolve().parents[1])
sys.path.append(project_path)
from configs import configs
from src.utils.utils import load_participant_data , standardize_columns

import os
import json
from typing import Dict, Tuple, List

import pandas as pd
import numpy as np



# -------------------------
# Subject Quality
# -------------------------

def subject_level_filter(gaze: pd.DataFrame) -> Tuple[bool, float]:
    total = len(gaze)
    if total == 0:
        return False, 1.0

    invalid = (
        (gaze["gazeIsValid"] == 0) &
        (gaze["isLeftEyeBlinking"] == 0) &
        (gaze["isRightEyeBlinking"] == 0)
    ).sum()

    invalid_ratio = invalid / total
    keep = invalid_ratio <= configs.SUBJECT_INVALID_THRESHOLD

    return keep, invalid_ratio


# -------------------------
# Invalid Block Detection
# -------------------------

def detect_invalid_blocks(
    df: pd.DataFrame,
    threshold=configs.INVALID_BLOCK_THRESHOLD
) -> List[Dict]:

    invalid_mask = (
        (df["gazeIsValid"] == 0) &
        (df["isLeftEyeBlinking"] == 0) &
        (df["isRightEyeBlinking"] == 0)
    )

    invalid_indices = df.index[invalid_mask]

    if len(invalid_indices) == 0:
        return []

    blocks = []
    start_idx = invalid_indices[0]
    end_idx = invalid_indices[0]

    for idx in invalid_indices[1:]:
        # check (if same block , extend it)
        if idx == end_idx + 1:
            end_idx = idx
        else:
            # end block
            blocks.append(_build_block(df, start_idx, end_idx, threshold))
            start_idx = idx
            end_idx = idx

    # last block
    blocks.append(_build_block(df, start_idx, end_idx, threshold))

    return blocks


def _build_block(df, start_idx, end_idx, threshold):
    start_time = df.loc[start_idx, "time"]
    end_time = df.loc[end_idx, "time"]

    duration = end_time - start_time

    return {
        "start_idx": int(start_idx),
        "end_idx": int(end_idx),
        "start_time": float(start_time),
        "end_time": float(end_time),
        "duration": float(duration),
        "length": int(end_idx - start_idx + 1),
        "is_long_block": bool(duration > threshold),
    }


# -------------------------
# Trial Quality
# -------------------------

def compute_trial_quality(
    trial_df: pd.DataFrame,
    level_duration: float
):

    if len(trial_df) < 2:
        return None

    # Missing (non-blink invalid)
    missing_mask = (
        (trial_df["gazeIsValid"] == 0) &
        (trial_df["isLeftEyeBlinking"] == 0) &
        (trial_df["isRightEyeBlinking"] == 0)
    )

    missing_count = missing_mask.sum()
    missing_ratio = missing_count / len(trial_df)

    # dt
    dt = trial_df["time"].diff().dropna()

    max_gap = dt.max()
    min_gap = dt.min()
    mean_gap = dt.mean()

    large_gaps = dt > configs.DT_GAP_THRESHOLD
    large_gaps_count = large_gaps.sum()
    large_gaps_indices = dt[large_gaps].index.tolist()


    # invalid blocks
    invalid_blocks = detect_invalid_blocks(trial_df)
    long_blocks = [b for b in invalid_blocks if b["is_long_block"]]

    is_short = level_duration < configs.MIN_TRIAL_DURATION

    return {
        "missing_count": int(missing_count),
        "missing_ratio": float(missing_ratio),

        "large_gaps_count": int(large_gaps_count),
        "large_gaps_indices": [int(i) for i in large_gaps_indices],
        "max_gap": float(max_gap),
        "min_gap": float(min_gap),
        "mean_gap": float(mean_gap),

        # "stability": float(stability),

        "invalid_blocks": invalid_blocks,
        "long_invalid_blocks": long_blocks,

        "trial_duration": float(level_duration),
        "is_short_duration": bool(is_short),
    }


def trial_passes_quality(q: Dict) -> Tuple[bool, str]:
    keep = True
    reason = []
    if q is None:
        keep = False
        reason.append("empty")

    if q["missing_ratio"] > configs.TRIAL_INVALID_THRESHOLD:
        keep = False
        reason.append("missing_ratio")

    if q["large_gaps_count"] > 0:
        keep = False 
        reason.append("large_gaps")



    if len(q["long_invalid_blocks"]) > 0:
        keep = False
        reason.append("long_invalid_blocks")

    if q["is_short_duration"]:
        keep = False
        reason.append("short_duration")

    return keep , reason


# -------------------------
# Reporting
# -------------------------

def compute_subject_task_ratios(data_dir: Path):
    results = {}

    for task in configs.TASKS:
        task_path = data_dir / task

        for pid in os.listdir(task_path):
            pid_int = int(pid)

            data = load_participant_data(task_path, pid_int)
            if data is None:
                continue

            gaze, _, _ = data
            keep, ratio = subject_level_filter(gaze)

            if pid not in results:
                results[pid] = {}

            results[pid][f"{task}_ratio"] = float(ratio)
            results[pid][f"{task}_keep"] = bool(keep)

    save_path = configs.TRIALS_REPORTS_PATH / "subjects_task_missing_ratio.json"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w") as f:
        json.dump(results, f, indent=4)

    return results


def compute_trial_level_analysis(data_dir: Path):

    for pid in range(1, configs.PARTICIPANTS_NO + 1):
        participant_result = {}

        for task in configs.TASKS:
            task_path = data_dir / task

            data = load_participant_data(task_path, pid)
            if data is None:
                continue

            gaze, levels, blinks = data 
            levels = standardize_columns(levels)

            trial_list = []

            for _, level_row in levels.iterrows():
                trial_no = level_row["level"]
                duration = level_row["duration"]

                trial_df = gaze[gaze["level"] == trial_no]

                if trial_df.empty:
                    continue

                # Trial Quality Dict   
                q = compute_trial_quality(trial_df, duration)

                keep, reason = trial_passes_quality(q)

                trial_list.append({
                    "trial_no": int(trial_no),
                    "accuracy": level_row["accuracy"],
                    "keep": bool(keep),
                    "reason": reason,
                    **q
                })

            participant_result[f"{task}_trials"] = trial_list

        save_path = configs.TRIALS_REPORTS_PATH / f"participant_{pid}_trial_analysis.json"
        save_path.parent.mkdir(parents=True, exist_ok=True)

        with open(save_path, "w") as f:
            json.dump(participant_result, f, indent=4)


def run():
    compute_subject_task_ratios(configs.RAW_DATA_PATH)
    compute_trial_level_analysis(configs.RAW_DATA_PATH)


if __name__ == "__main__":
    run()