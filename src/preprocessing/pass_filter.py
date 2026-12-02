# src/preprocessing/lowpass_filter.py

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
from src.utils.utils import load_participant_data, standardize_columns


from scipy.signal import butter, filtfilt


# -------------------------
# Columns to filter
# -------------------------

FILTER_COLS = [
    "gazeOrigin_x", "gazeOrigin_y", "gazeOrigin_z",
    "gazeDirection_x", "gazeDirection_y", "gazeDirection_z",
    "gaze_hit_x", "gaze_hit_y", "gaze_hit_z",
]


# -------------------------
# Butterworth filter
# -------------------------

def butter_lowpass_filter(signal, cutoff, fs, order=2):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist

    # avoid invalid cutoff
    if normal_cutoff >= 1:
        return signal

    b, a = butter(order, normal_cutoff, btype='low', analog=False)

    try:
        filtered = filtfilt(b, a, signal)
    except ValueError:
        # happens if signal too short
        return signal

    return filtered


# -------------------------
# Estimate sampling rate
# -------------------------


def estimate_sampling_rate(time_series: pd.Series):
    fs = 1 / np.median(np.diff(time_series))
    return fs


# -------------------------
# Apply filter to one trial
# -------------------------

def filter_trial(trial_df: pd.DataFrame):

    trial_df = trial_df.sort_values("time").copy()

    fs = estimate_sampling_rate(trial_df["time"])

    if fs is None:
        return trial_df

    cutoff = configs.LOWPASS_CUTOFF  

    for col in FILTER_COLS:

        signal = trial_df[col].values

        # skip if too short or contains NaN
        if len(signal) < 10:
            continue

        if np.isnan(signal).any():
            continue

        filtered_signal = butter_lowpass_filter(signal, cutoff, fs)

        trial_df[col] = filtered_signal

    return trial_df


# -------------------------
# Per participant
# -------------------------

def filter_participant(pid: int):

    for task in configs.TASKS:

        input_dir = configs.INTERPOLATED_DATA_PATH / task / str(pid)
        if not input_dir.exists():
            continue

        gaze_path = input_dir / f"gaze_interpolated{pid}.pkl"
        levels_path = input_dir / f"levels_interpolated{pid}.pkl"

        if not gaze_path.exists():
            continue

        gaze = pd.read_pickle(gaze_path)
        levels = pd.read_pickle(levels_path)


        filtered_trials = []

        for level, trial_df in gaze.groupby("level"):

            trial_filtered = filter_trial(trial_df)

            filtered_trials.append(trial_filtered)

        if not filtered_trials:
            continue

        gaze_filtered = pd.concat(filtered_trials).sort_values("time")

        # -------------------------
        # Save
        # -------------------------
        save_dir = configs.LOWPASS_DATA_PATH / task / str(pid)
        save_dir.mkdir(parents=True, exist_ok=True)

      
        gaze_filtered.to_pickle(save_dir / f"gaze_lowpass{pid}.pkl")
        levels.to_pickle(save_dir / f"levels_lowpass{pid}.pkl")


# -------------------------
# Run
# -------------------------
def run():
    for pid in range(1, configs.PARTICIPANTS_NO + 1):
        if pid in configs.FILTERED_PARTICIPANTS:
            continue

        filter_participant(pid)


if __name__ == "__main__":
    run()