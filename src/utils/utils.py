from pathlib import Path
import sys

project_path = str(Path().resolve().parents[1])
sys.path.append(project_path)
from configs import configs


from typing import Dict, Tuple, List

import pandas as pd
import numpy as np

# -------------------------
# IO Utilities
# -------------------------


def compute_head_relative_vectors(gaze_hit_window, gaze_origin_window):
    mean_origin = np.mean(gaze_origin_window, axis=0)
    vectors = gaze_hit_window - mean_origin
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vectors / norms


def compute_angular_velocity(vectors_norm, timestamps):
    """
    Compute angular velocity (deg/s) between consecutive gaze points.
    """
    angular_velocities = []
    for i in range(len(timestamps)-1): # length of vilocities is (points_length - 1)  
        dot = np.clip(np.dot(vectors_norm[i], vectors_norm[i+1]), -1.0, 1.0)
        angle_deg = np.arccos(dot) * 180 / np.pi
        delta_t = timestamps[i+1] - timestamps[i]
        if delta_t > 0:
            angular_velocities.append(angle_deg / delta_t)
        else:
            angular_velocities.append(0)
    return np.array(angular_velocities)


def load_participant_data(task_path: Path, participant_id: int):
    participant_path = task_path / str(participant_id)

    gaze_file = participant_path / f"gaze_data{participant_id}.pkl"
    level_file = participant_path / f"level_events{participant_id}.pkl"
    blink_file = participant_path / f"blink_data{participant_id}.pkl"
    

    if not gaze_file.exists():
        print("gaze_file",gaze_file)
        return None

    gaze = pd.read_pickle(gaze_file)
    levels = pd.read_pickle(level_file)
    blinks = pd.read_pickle(blink_file)

    
    return gaze, levels, blinks


COLUMN_MAPPING = {
    "Level": "level",
    "StartTime": "start_time",
    "startTime": "start_time",
    "EndTime": "end_time",
    "endTime": "end_time",
    "Duration": "duration",
    "Accuracy": "accuracy",
    "isCorrect": "accuracy",
    "SelectionTimes": "selection_times",
}


def standardize_columns(levels):
    levels = levels.rename(columns=COLUMN_MAPPING)
    return levels