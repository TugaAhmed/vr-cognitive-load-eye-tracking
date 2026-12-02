# src/preprocessing/interpolation.py

import sys
from pathlib import Path
from typing import List, Dict
# add project path to python import system to import configs.py
project_path = str(Path().resolve().parents[1])
sys.path.append(project_path)

import pandas as pd
import numpy as np

from configs import configs
from src.preprocessing.quality_reporting import detect_invalid_blocks


# -------------------------
# Columns to interpolate
# # -------------------------

INTERPOLATION_COLS = [
    "gazeOrigin_x", "gazeOrigin_y", "gazeOrigin_z",
    "gazeDirection_x", "gazeDirection_y", "gazeDirection_z",
    "gaze_hit_x", "gaze_hit_y", "gaze_hit_z",
]


# -------------------------
# Core interpolation logic
# -------------------------

def fill_object_nearest(df):
    df = df.copy()
    valid_mask = df["object_name"].notna()

    if valid_mask.sum() == 0:
        return df

    valid_indices = np.where(valid_mask)[0]
    filled_objects = df["object_name"].copy()

    for i in range(len(df)):
        if pd.notna(df.loc[df.index[i], "object_name"]):
            continue

        prev_idx = valid_indices[valid_indices < i]
        next_idx = valid_indices[valid_indices > i]

        prev_idx = prev_idx[-1] if len(prev_idx) > 0 else None
        next_idx = next_idx[0] if len(next_idx) > 0 else None

        t = df.loc[df.index[i], "time"]

        dist_prev = abs(t - df.loc[df.index[prev_idx], "time"]) if prev_idx is not None else np.inf
        dist_next = abs(df.loc[df.index[next_idx], "time"] - t) if next_idx is not None else np.inf

        if dist_prev <= dist_next:
            filled_objects.iloc[i] = df.loc[df.index[prev_idx], "object_name"]
        else:
            filled_objects.iloc[i] = df.loc[df.index[next_idx], "object_name"]

    df["object_name"] = filled_objects
    return df




def interpolate_short_blocks(
    df: pd.DataFrame,
    invalid_blocks: List[Dict],
    threshold: float,
) -> pd.DataFrame:

    df = df.copy()

    # -------------------------
    # NEW: define blink mask
    # -------------------------
    blink_mask = (
        (df["isLeftEyeBlinking"] == 1) |
        (df["isRightEyeBlinking"] == 1)
    )

    for block in invalid_blocks:

        # if block["duration"] > threshold:
        #     continue

        start_idx = block["start_idx"]
        end_idx = block["end_idx"]

        prev_idx = start_idx - 1
        next_idx = end_idx + 1

        has_prev = prev_idx in df.index
        has_next = next_idx in df.index

        # -------------------------
        # NEW: check if anchors are blink
        # -------------------------
        prev_is_blink = has_prev and blink_mask.loc[prev_idx]
        next_is_blink = has_next and blink_mask.loc[next_idx]

        # -------------------------
        # CASE 1: both anchors exist AND NOT blink → linear interpolation
        # -------------------------
        if has_prev and has_next and not prev_is_blink and not next_is_blink:

            t_start = df.loc[prev_idx, "time"]
            t_end = df.loc[next_idx, "time"]

            if t_end == t_start:
                continue

            for col in INTERPOLATION_COLS:
                v_start = df.loc[prev_idx, col]
                v_end = df.loc[next_idx, col]

                if pd.isna(v_start) or pd.isna(v_end):
                    continue

                for idx in range(start_idx, end_idx + 1):
                    t_i = df.loc[idx, "time"]
                    r = (t_i - t_start) / (t_end - t_start)
                    df.loc[idx, col] = v_start + (v_end - v_start) * r

        # -------------------------
        # CASE 2: prev anchor is blink → use next (backward fill)
        # -------------------------
        elif has_next and (not has_prev or prev_is_blink):

            for col in INTERPOLATION_COLS:
                v_end = df.loc[next_idx, col]

                if pd.isna(v_end):
                    continue

                df.loc[start_idx:end_idx, col] = v_end

        # -------------------------
        # CASE 3: next anchor is blink → use prev (forward fill)
        # -------------------------
        elif has_prev and (not has_next or next_is_blink):

            for col in INTERPOLATION_COLS:
                v_start = df.loc[prev_idx, col]

                if pd.isna(v_start):
                    continue

                df.loc[start_idx:end_idx, col] = v_start

        # -------------------------
        # CASE 4: no usable anchors
        # -------------------------
        else:
            continue

    return df


# -------------------------
# Pipeline per participant
# -------------------------

def interpolate_participant(pid: int):
    for task in configs.TASKS:

        input_dir = configs.FILTERED_DATA_PATH / task / str(pid)
        if not input_dir.exists():
            continue

        gaze_path = input_dir / f"gaze_filtered{pid}.pkl"
        levels_path = input_dir / f"levels_filtered{pid}.pkl"

        if not gaze_path.exists():
            continue

        gaze = pd.read_pickle(gaze_path)
        levels = pd.read_pickle(levels_path)

        # group by trial (level)
        interpolated_trials = []

        for level, trial_df in gaze.groupby("level"):

            trial_df = trial_df.sort_values("time").copy()

            # detect invalid blocks again (on filtered data)
            invalid_blocks = detect_invalid_blocks(
                trial_df,
                threshold=configs.INVALID_BLOCK_THRESHOLD
            )

            # interpolate trial df
            trial_df_interp = interpolate_short_blocks(
                trial_df,
                invalid_blocks,
                threshold=configs.INVALID_BLOCK_THRESHOLD,
            )
            trial_df_interp = fill_object_nearest(trial_df_interp)

            interpolated_trials.append(trial_df_interp)

        if not interpolated_trials:
            continue

        # combine trials
        gaze_interpolated = pd.concat(interpolated_trials).sort_values("time")

        # -------------------------
        # Save
        # -------------------------
        save_dir = configs.INTERPOLATED_DATA_PATH / task / str(pid)
        save_dir.mkdir(parents=True, exist_ok=True)

        
        gaze_interpolated.to_pickle(save_dir / f"gaze_interpolated{pid}.pkl")
        levels.to_pickle(save_dir / f"levels_interpolated{pid}.pkl")


# -------------------------
# Entry point
# -------------------------

def run():
    for pid in range(1, configs.PARTICIPANTS_NO + 1):
        if pid in configs.FILTERED_PARTICIPANTS:
            continue

        interpolate_participant(pid)


if __name__ == "__main__":
    run()

