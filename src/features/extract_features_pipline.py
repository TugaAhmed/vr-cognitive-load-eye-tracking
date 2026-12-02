import sys
from pathlib import Path
project_path = str(Path().resolve().parents[1])
sys.path.append(project_path)
from configs import configs
import pandas as pd
import numpy as np
from src.utils.utils import standardize_columns

from fixation_features import extract_fixation_features
from saccade_features import extract_saccade_features
from blink_features import extract_blink_features
from temporal_gaze_features import extract_temporal_gaze_features


# =========================
# ACCURACY HELPERS
# =========================

def parse_accuracy_string(s):
    if pd.isnull(s):
        return []
    s = s.strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    parts = [x.strip().lower() for x in s.split(",")]
    return [p for p in parts if p != ""]


def compute_is_correct(accuracy_value):
    items = parse_accuracy_string(accuracy_value)
    if not items:
        return False
    yes_count = sum(1 for x in items if x == "yes")
    if len(items) <= configs.MEMORY_CAPACITY_LIMT:
        return len(items) == yes_count
    else:
        return yes_count >= configs.MEMORY_CAPACITY_LIMT


# =========================
# CONFIG
# =========================
OUTPUT_PATH = configs.EXTRACTED_FEATURES
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# =========================
# LOAD DATA
# =========================
def load_participant_data(task_path: Path, participant_id: int):
    participant_path = task_path / str(participant_id)
    gaze_file = participant_path / f"gaze_lowpass{participant_id}.pkl"
    level_file = participant_path / f"levels_lowpass{participant_id}.pkl"

    if not gaze_file.exists():
        return None, None

    gaze = pd.read_pickle(gaze_file)
    levels = pd.read_pickle(level_file)
    return gaze, levels


# =========================
# FEATURE EXTRACTION
# =========================
def process_level(df_level, level_id):
    blink_features = extract_blink_features(df_level)
    fixations, fixation_features = extract_fixation_features(df_level)
    saccades, saccade_features = extract_saccade_features(df_level)

    temporal_features = extract_temporal_gaze_features(df_level)
    features = {}
    features.update(blink_features)
    features.update(fixation_features)
    features.update(saccade_features)
    features.update(temporal_features)

    return features


# =========================
# PIPELINE (ALL TASKS)
# =========================
def extract_all_features():

    for task in configs.TASKS:
        print(f"\n========== Processing task: {task} ==========")
        DATA_PATH = configs.LOWPASS_DATA_PATH / task

        task_output_dir = OUTPUT_PATH / task
        task_output_dir.mkdir(parents=True, exist_ok=True)
        all_rows = []

        for participant_id in range(1, configs.PARTICIPANTS_NO + 1):
            if participant_id in configs.FILTERED_PARTICIPANTS:
                continue

            gaze, levels = load_participant_data(DATA_PATH, participant_id)
            if gaze is None:
                continue
            
            levels = standardize_columns(levels)
            print(f"Processing participant {participant_id}")

            for _, level_row in levels.iterrows():
                level_id = level_row["level"]
                df_level = gaze[gaze["level"] == level_id].copy()

                if len(df_level) < 10:
                    continue

                features = process_level(df_level, level_id)
                # metadata
                features["participant_id"] = participant_id
                features["level"] = level_id
                features["level_duration"] = level_row["duration"]

                # =========================
                # TASK-SPECIFIC LOGIC
                # =========================
                if task == "restorer":
                    features["accuracy"] = compute_is_correct(
                        level_row.get("accuracy", np.nan) )
                else:
                    features["accuracy"] = level_row.get("accuracy", np.nan)

                all_rows.append(features)

        df_features = pd.DataFrame(all_rows)
        output_file = task_output_dir / f"{task}_features.pkl"
        df_features.to_pickle(output_file)

        print(f"\n✅ Saved: {output_file}")
        print(f"Shape: {df_features.shape}")


# =========================
# RUN
# =========================
if __name__ == "__main__":
    extract_all_features()