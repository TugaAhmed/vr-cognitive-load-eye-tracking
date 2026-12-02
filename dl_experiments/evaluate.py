import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from models.build_model import load_checkpoint
from metrics import (
    calculate_metrics,
    calculate_test_metrics,
)

from pathlib import Path
import matplotlib.pyplot as plt




def evaluate_model(
    checkpoint_path,
    test_loader,
    test_set,
    device,
    output_dir,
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

            y_true.extend(y.numpy())
            y_prob.extend(probabilities.cpu().numpy())

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    # Use the threshold saved in the selected checkpoint
    threshold = checkpoint.get("threshold", 0.5)

    y_pred = (y_prob >= threshold).astype(int)

    # Overall results
    overall_metrics = calculate_test_metrics(
        y_true, y_pred
    )

    # Include probability-based metrics
    probability_metrics = calculate_metrics(
        y_true,
        y_prob,
        threshold,
    )

    overall_metrics.update({
        "balanced_accuracy":
            probability_metrics["balanced_accuracy"],

        "precision":
            probability_metrics["precision"],

        "recall":
            probability_metrics["recall"],

        "specificity":
            probability_metrics["specificity"],

        "roc_auc":
            probability_metrics["roc_auc"],

        "pr_auc":
            probability_metrics["pr_auc"],
    })

    # Per-participant results
    participant_ids = np.asarray(
        test_set["participant"]
    )

    participant_results = []

    for participant_id in sorted(np.unique(participant_ids)):

        mask = participant_ids == participant_id

        metrics = calculate_test_metrics(
            y_true[mask],
            y_pred[mask],
        )

        metrics["participant"] = participant_id

        participant_results.append(metrics)

    participant_metrics = pd.DataFrame(
        participant_results
    )

    # Individual trial predictions
    test_predictions = pd.DataFrame({
        "participant": test_set["participant"],
        "task": test_set["task"],
        "y_true": y_true,
        "y_probability": y_prob,
        "y_pred": y_pred,
    })

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_predictions.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )

    pd.DataFrame([overall_metrics]).to_csv(
        output_dir / "overall_test_metrics.csv",
        index=False,
    )

    participant_metrics.to_csv(
        output_dir / "participant_test_metrics.csv",
        index=False,
    )

    print("\nSelected checkpoint:", checkpoint_path)
    print("Selected epoch:", checkpoint["epoch"])
    print("Threshold:", threshold)

    print("\nOverall test performance:")
    print(pd.DataFrame([overall_metrics]).round(4))

    print("\nPer-participant test performance:")
    print(participant_metrics.round(4))

    return {
        "model": model,
        "checkpoint": checkpoint,
        "y_true": y_true,
        "y_prob": y_prob,
        "y_pred": y_pred,
        "overall_metrics": overall_metrics,
        "participant_metrics": participant_metrics,
        "test_predictions": test_predictions,
    }




def plot_training_history(
    history_df,
    model_name,
    output_dir,
):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    axes[0].plot(
        history_df["epoch"],
        history_df["train_loss"],
        label="Training Loss",
    )

    axes[0].plot(
        history_df["epoch"],
        history_df["val_loss"],
        label="Validation Loss",
    )

    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # F1
    axes[1].plot(
        history_df["epoch"],
        history_df["train_f1"],
        label="Training F1",
    )

    axes[1].plot(
        history_df["epoch"],
        history_df["val_f1"],
        label="Validation F1",
    )

    axes[1].set_title("Training and Validation F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle(f"{model_name.upper()} Training History")

    plt.tight_layout()

    plt.savefig(
        output_dir / "training_history.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()





def plot_test_results(
    results,
    model_name,
    output_dir,
):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    participant_metrics = results["participant_metrics"]
    overall_metrics = results["overall_metrics"]

    y_true = results["y_true"]
    y_pred = results["y_pred"]

    # Participant performance
    metrics_to_plot = [
        "accuracy", "f1", "FPR", "TPR"
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.flatten()

    for ax, metric in zip(axes, metrics_to_plot):

        ax.bar(
            participant_metrics["participant"].astype(str),
            participant_metrics[metric],
        )

        ax.axhline(
            overall_metrics[metric],
            linestyle="--",
            label="Overall",
        )

        ax.set_title(metric.upper())
        ax.set_xlabel("Participant")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle(
        f"{model_name.upper()} Test Performance"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "participant_performance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Class 0", "Class 1"],
    )

    disp.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
    )

    ax.set_title(
        f"{model_name.upper()} Test Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()