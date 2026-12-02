import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import sys
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


from pathlib import Path
project_path = str(Path().resolve().parents[0])
sys.path.append(project_path)

from configs.configs import (
    LOWPASS_DATA_PATH,
    TASKS,
    MEMORY_CAPACITY_LIMT,
    PARTICIPANTS_NO,
    FILTERED_PARTICIPANTS,
    TEST_PARTICIPANTS,
    VALIDATION_SIZE,
    RANDOM_SEED,
    FEATURES,
)



def load_participant_data(task_path: Path, participant_id: int):
    participant_path = task_path / str(participant_id)
    
    gaze_file = participant_path / f"gaze_lowpass{participant_id}.pkl"
    level_file = participant_path / f"levels_lowpass{participant_id}.pkl"

    if not gaze_file.exists():
        print(f"missing files for participant {participant_id}")
        return None, None

    gaze = pd.read_pickle(gaze_file)
    levels = pd.read_pickle(level_file)

    return gaze, levels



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

    if len(items) <= MEMORY_CAPACITY_LIMT:
        return len(items) == yes_count
    else:
        return yes_count >= MEMORY_CAPACITY_LIMT
    

def extract_trials(gaze, levels, task_name):
    trials = []
    labels = []

    for level_id, level_df in gaze.groupby("level"):
        trial = level_df.sort_values("time")

        X = trial[FEATURES].astype(float).values

        level_info = levels[levels["level"] == level_id]
        acc_value = level_info["accuracy"].values[0]

        # ===== TASK-SPECIFIC LABEL =====
        if task_name == "restorer":
            acc_value = int(compute_is_correct(acc_value))

        y = 1 if acc_value else 0

        trials.append(X)
        labels.append(y)

    return trials, labels


def subset_trials(trials, labels, participants, tasks, idx):
    return {
        "X": [trials[i] for i in idx],
        "y": np.asarray(labels)[idx].astype(int),
        "participant": np.asarray(participants)[idx],
        "task": np.asarray(tasks)[idx],
    }


def prepare_data():

    all_trials = []
    all_labels = []
    all_participants = []
    all_tasks = []

    for task in TASKS:
        task_path = LOWPASS_DATA_PATH / task
        for participant_id in range(1, PARTICIPANTS_NO + 1):
            if participant_id in FILTERED_PARTICIPANTS:
                continue

            gaze, levels = load_participant_data(
                task_path, participant_id
            )

            if gaze is None:
                continue


            trials, labels = extract_trials(
                gaze, levels, task
            )

            for trial, label in zip(trials, labels):

                trial = np.asarray(trial, dtype=np.float32)

                if trial.ndim != 2 or len(trial) == 0:
                    raise ValueError("Invalid trial sequence")

                if trial.shape[1] != len(FEATURES):
                    raise ValueError("Unexpected feature dimension")

                if label not in (0, 1):
                    raise ValueError("Invalid label")

            all_trials.extend(trials)
            all_labels.extend(labels)
            all_participants.extend(
                [participant_id] * len(trials)
            )
            all_tasks.extend([task] * len(trials))

    all_labels = np.asarray(all_labels, dtype=np.int64)
    all_participants = np.asarray(all_participants)
    all_tasks = np.asarray(all_tasks)

    # Separate held-out test participants
    test_mask = np.isin(
        all_participants, TEST_PARTICIPANTS
    )

    train_mask = ~test_mask

    train_trials = [
        x for x, keep in zip(all_trials, train_mask) if keep
    ]

    test_trials = [
        x for x, keep in zip(all_trials, test_mask) if keep
    ]

    train_labels = all_labels[train_mask]
    test_labels = all_labels[test_mask]

    train_participants = all_participants[train_mask]
    test_participants = all_participants[test_mask]

    train_tasks = all_tasks[train_mask]
    test_tasks = all_tasks[test_mask]

    # Participant-independent train/validation split
    indices = np.arange(len(train_trials))

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_SEED,
    )

    train_idx, val_idx = next(
        splitter.split(indices, groups=train_participants)
    )

    assert set(train_participants[train_idx]).isdisjoint(
        set(train_participants[val_idx])
    )

    assert set(train_participants[train_idx]).isdisjoint(
        TEST_PARTICIPANTS
    )

    assert set(train_participants[val_idx]).isdisjoint(
        TEST_PARTICIPANTS
    )

    train_set = subset_trials(
        train_trials, train_labels,
        train_participants, train_tasks, train_idx
    )

    val_set = subset_trials(
        train_trials, train_labels,
        train_participants, train_tasks, val_idx
    )

    test_set = {
        "X": test_trials,
        "y": test_labels,
        "participant": test_participants,
        "task": test_tasks,
    }

    return train_set, val_set, test_set