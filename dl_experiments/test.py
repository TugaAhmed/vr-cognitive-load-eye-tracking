
import os
import sys
from pathlib import Path
project_path = str(Path().resolve().parents[0])
sys.path.append(project_path)

import torch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configs.configs import (
    FEATURES,
    BATCH_SIZE,
    RANDOM_SEED,
    RESULTS_PATH,
)

from prepare_data import prepare_data
from data_loader import make_loader
from metrics import (calculate_metrics, 
                     calculate_test_metrics , 
                     calculate_participants_metrics , 
                     calculate_task_metrics)

from models.build_model import load_checkpoint




def evaluate_model(
    checkpoint_path,
    test_loader,
    test_set,
    device,
):

    model, checkpoint = load_checkpoint(
        checkpoint_path,
        device,
    )

    y_true = []
    y_prob = []

    model.eval()

    with torch.no_grad():

        for X, lengths, y in test_loader:

            X = X.to(device)

            logits = model(X, lengths)
            probabilities = torch.sigmoid(logits)

            y_true.extend(y.cpu().numpy().reshape(-1))
            y_prob.extend(probabilities.cpu().numpy().reshape(-1))

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    # Use threshold saved in checkpoint
    threshold = checkpoint.get("threshold", 0.5)

    y_pred = (y_prob >= threshold).astype(int)

    # Overall metrics
    overall_metrics = calculate_test_metrics(
        y_true, y_pred
    )

    probability_metrics = calculate_metrics(
        y_true,
        y_prob,
        threshold,
    )

    overall_metrics.update({
        "balanced_accuracy": probability_metrics["balanced_accuracy"],
        "precision": probability_metrics["precision"],
        "recall": probability_metrics["recall"],
        "specificity": probability_metrics["specificity"],
        "roc_auc": probability_metrics["roc_auc"],
        "pr_auc": probability_metrics["pr_auc"],
    })

    # Individual trial predictions
    test_predictions = pd.DataFrame({
        "participant": test_set["participant"],
        "task": test_set["task"],
        "y_true": y_true,
        "y_probability": y_prob,
        "y_pred": y_pred,
    })

    # Per-task metrics
    task_metrics = calculate_task_metrics(test_predictions)

    # Per-participant metrics
    participant_metrics = calculate_participants_metrics(
        test_predictions
    )

    # Checkpoint information
    checkpoint_info = {
        "checkpoint": Path(checkpoint_path).name,
        "epoch": checkpoint.get("epoch", None),
        "threshold": threshold,
    }

    overall_metrics.update(checkpoint_info)

    task_metrics.insert(
        0, "checkpoint", checkpoint_info["checkpoint"]
    )
    task_metrics.insert(
        1, "epoch", checkpoint_info["epoch"]
    )

    participant_metrics.insert(
        0, "checkpoint", checkpoint_info["checkpoint"]
    )
    participant_metrics.insert(
        1, "epoch", checkpoint_info["epoch"]
    )

    return overall_metrics, task_metrics, participant_metrics



def main(model_name="cnn_lstm2"):

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Model-specific paths
    model_dir = RESULTS_PATH / model_name
    checkpoints_dir = model_dir / "checkpoints"

    if not checkpoints_dir.exists():
        raise FileNotFoundError(
            f"Checkpoints folder not found: {checkpoints_dir}"
        )

    # Discover all checkpoint files
    checkpoint_paths = list(checkpoints_dir.glob("*.pt"))

    if not checkpoint_paths:
        raise FileNotFoundError(
            f"No checkpoint files found in {checkpoints_dir}"
        )

    # Optional: consistent ordering for evaluation
    checkpoint_paths.sort(key=lambda p: p.name)

    print(f"\nFound {len(checkpoint_paths)} checkpoints:")
    for path in checkpoint_paths:
        print(f"  - {path.name}")

    # Prepare test data only once
    # Current prepare_data() returns four values, including scaler_info.
    _, _, test_set = prepare_data()

    # Create test DataLoader only once
    test_loader = make_loader(
        test_set,
        shuffle=False,
        device=DEVICE,
    )

    # Store results from all checkpoints
    all_overall_metrics = []
    all_task_metrics = []
    all_participant_metrics = []

    # Evaluate every checkpoint
    for i, checkpoint_path in enumerate(checkpoint_paths, start=1):

        print(
            f"\n[{i}/{len(checkpoint_paths)}] "
            f"Evaluating: {checkpoint_path.name}"
        )

        overall, task_metrics, participant_metrics = evaluate_model(
            checkpoint_path=checkpoint_path,
            test_loader=test_loader,
            test_set=test_set,
            device=DEVICE,
        )

        all_overall_metrics.append(overall)
        all_task_metrics.append(task_metrics)
        all_participant_metrics.append(participant_metrics)

        print("\nOverall metrics:")
        print(pd.DataFrame([overall]).round(4))

    # ==========================================
    # Create result DataFrames
    # ==========================================

    overall_df = pd.DataFrame(all_overall_metrics)

    task_df = pd.concat(
        all_task_metrics,
        ignore_index=True,
    )

    participant_df = pd.concat(
        all_participant_metrics,
        ignore_index=True,
    )

    # Sort overall results by accuracy (highest first)
    overall_df = overall_df.sort_values(
        by="accuracy",
        ascending=False,
    ).reset_index(drop=True)

    # Save results
    overall_df.to_csv(
        model_dir / "all_checkpoints_overall_metrics.csv",
        index=False,
    )

    task_df.to_csv(
        model_dir / "all_checkpoints_task_metrics.csv",
        index=False,
    )

    participant_df.to_csv(
        model_dir / "all_checkpoints_participant_metrics.csv",
        index=False,
    )

    # Display sorted overall results
    print("\n==========================================")
    print("ALL CHECKPOINTS - OVERALL TEST PERFORMANCE")
    print("==========================================")

    print(overall_df.round(4).to_string(index=False))

    print("\nResults saved in:", model_dir)

    return overall_df, task_df, participant_df



if __name__ == "__main__":
    overall_df, task_df, participant_df = main(
        model_name="transformer"  
    )