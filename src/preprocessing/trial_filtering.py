# src/preprocessing/trial_filtering.py
from pathlib import Path
import sys
import pandas as pd
# add project path to python import system to import configs.py
project_path = str(Path().resolve().parents[1])
sys.path.append(project_path)

import json
from typing import Dict, List

from configs import configs
from src.utils.utils import load_participant_data, standardize_columns


# -------------------------
# Helpers
# -------------------------

def load_trial_report(pid: int) -> Dict:
    report_path = configs.TRIALS_REPORTS_PATH / f"participant_{pid}_trial_analysis.json"
    
    if not report_path.exists():
        return None

    with open(report_path, "r") as f:
        return json.load(f)


def should_salvage_first_trial(trial: Dict, trial_df: pd.DataFrame) -> bool:
    """
    Check if first trial (trial 0) can be salvaged by trimming first 0.5s.
    
    Conditions:
    - trial_no == 0
    - failed due to large_gaps
    - large gaps occur within first 0.5 sec
    """

    if trial["trial_no"] != 0:
        return False

    if "large_gaps" not in trial["reason"] or len(trial["reason"]) != 1 :
        return False

    gap_indices = trial.get("large_gaps_indices", [])

    if not gap_indices:
        return False

    start_time = trial_df["time"].iloc[0]

    for idx in gap_indices:
        if idx >= len(trial_df):
            continue

        t = trial_df.iloc[idx]["time"]

        # if any gap is outside 0.5s → cannot salvage
        if (t - start_time) > configs.INITIAL_TRIM_SECONDS:
            return False
        
    # return True if large_gaps_indices are within the first 0.5 sec of trial 0
    return True


def trim_initial_segment(trial_df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove first 0.5 seconds of trial
    """
    start_time = trial_df["time"].iloc[0]
    return trial_df[trial_df["time"] >= (start_time + configs.INITIAL_TRIM_SECONDS)].copy()


# -------------------------
# Core Processing
# -------------------------

def filter_trials_for_participant(pid: int):
    report = load_trial_report(pid)

    if report is None:
        return

    participant_metadata = {}

    for task in configs.TASKS:
        task_key = f"{task}_trials"

        if task_key not in report:
            continue

        task_path = configs.RAW_DATA_PATH / task

        data = load_participant_data(task_path, pid)
        if data is None:
            continue

        gaze, levels, blinks  = data
        levels = standardize_columns(levels)

        kept_trials = []
        removed_trials = []
        filtered_gaze_list = []
        filtered_levels_list = [] 


        for trial in report[task_key]:
            trial_no = trial["trial_no"]
            trial_df = gaze[gaze["level"] == trial_no].copy()
            level_row = levels[levels["level"] == trial_no]

            if trial_df.empty or level_row.empty:
                continue

            keep = trial["keep"]
            reason = trial["reason"]

            # -------------------------
            # CASE 1: Good trial → keep
            # -------------------------
            if keep:
                filtered_gaze_list.append(trial_df)
                filtered_levels_list.append(level_row)
                kept_trials.append(trial_no)
                continue

            # -------------------------
            # CASE 2: First trial fix
            # -------------------------
            if should_salvage_first_trial(trial, trial_df):
                trimmed_df = trim_initial_segment(trial_df)

                if not trimmed_df.empty:
                    filtered_gaze_list.append(trimmed_df)
                    filtered_levels_list.append(level_row)
                    kept_trials.append(trial_no)
                    continue

            # -------------------------
            # CASE 3: Remove trial
            # -------------------------
            removed_trials.append({
                "trial_no": trial_no,
                "reason": reason
            })

        # -------------------------
        # Save filtered gaze
        # -------------------------
        if len(kept_trials) < len(removed_trials) :
            continue
            
        if filtered_gaze_list:
            filtered_gaze = pd.concat(filtered_gaze_list).sort_values("time")
            filtered_levels = pd.concat(filtered_levels_list).sort_values("level")

            save_dir = configs.FILTERED_DATA_PATH / task / str(pid)
            save_dir.mkdir(parents=True, exist_ok=True)

            # save gaze
            filtered_gaze.to_pickle(save_dir / f"gaze_filtered{pid}.pkl")

            # save levels
            filtered_levels.to_pickle(save_dir / f"levels_filtered{pid}.pkl")

        # -------------------------
        # Save metadata
        # -------------------------
        participant_metadata[task] = {
            "kept_trials": kept_trials,
            "removed_trials": removed_trials,
            "num_kept": len(kept_trials),
            "num_removed": len(removed_trials),
        }

    # -------------------------
    # Save metadata JSON
    # -------------------------
    metadata_path = configs.TRIALS_METADATA_PATH / f"participant_{pid}_filtered_metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)


    with open(metadata_path, "w") as f:
        json.dump(participant_metadata, f, indent=4)


def run():
    for pid in range(1, configs.PARTICIPANTS_NO + 1):
        if pid in configs.FILTERED_PARTICIPANTS : 
            continue
        filter_trials_for_participant(pid)


if __name__ == "__main__":
    run()