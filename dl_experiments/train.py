import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path

from configs.configs import (
    MAX_EPOCHS,
    PATIENCE,
    MIN_DELTA,
    LEARNING_RATE,
    WEIGHT_DECAY,
    CLASSIFICATION_THRESHOLD,
)

from metrics import calculate_metrics
from models.build_model import save_checkpoint


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
):

    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    n_samples = 0

    labels_all = []
    probabilities_all = []

    context = (
        torch.enable_grad()
        if training
        else torch.no_grad()
    )

    with context:

        for X, lengths, y in loader:

            X = X.to(device)
            y = y.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(X, lengths)
            loss = criterion(logits, y)

            if training:

                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                optimizer.step()

            batch_size = len(y)

            total_loss += loss.item() * batch_size
            n_samples += batch_size

            probabilities = torch.sigmoid(logits)

            labels_all.extend(y.detach().cpu().numpy())

            probabilities_all.extend(
                probabilities.detach().cpu().numpy()
            )

    average_loss = total_loss / max(n_samples, 1)

    labels_all = np.asarray(labels_all)
    probabilities_all = np.asarray(probabilities_all)

    metrics = calculate_metrics(
        labels_all,
        probabilities_all,
        CLASSIFICATION_THRESHOLD,
    )

    return (
        average_loss,
        metrics,
        labels_all,
        probabilities_all,
    )


def train_model(
    model,
    model_name,
    model_config,
    train_loader,
    val_loader,
    train_set,
    device,
    output_dir,
    features,
    seed,
):

    output_dir = Path(output_dir)

    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Save only the best class-0 F1 checkpoint
    best_f1_path = checkpoint_dir / "best_model_f1_class0.pt"

    # Class weighting
    counts = np.bincount(
        train_set["y"],
        minlength=2,
    )

    if np.any(counts == 0):
        raise ValueError(
            f"Training set must contain both classes: {counts}"
        )

    pos_weight = torch.tensor(
        counts[0] / counts[1],
        dtype=torch.float32,
        device=device,
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    history = []

    best_f1_class0 = -np.inf
    best_f1_epoch = None

    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):

        # -------------------------
        # Training
        # -------------------------
        train_loss, train_metrics, _, _ = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
        )

        # -------------------------
        # Validation
        # -------------------------
        val_loss, val_metrics, _, _ = run_epoch(
            model,
            val_loader,
            criterion,
            device,
        )

        # -------------------------
        # Record history
        # -------------------------
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }

        row.update({
            f"train_{k}": v
            for k, v in train_metrics.items()
        })

        row.update({
            f"val_{k}": v
            for k, v in val_metrics.items()
        })

        history.append(row)

        # Select best class-0 F1
        current_f1_class0 = val_metrics["f1_class0"]

        if current_f1_class0 > best_f1_class0 + MIN_DELTA:

            best_f1_class0 = current_f1_class0
            best_f1_epoch = epoch

            epochs_without_improvement = 0

            print(
                f"********** BEST CLASS-0 F1: "
                f"{best_f1_class0:.4f} **********"
            )

            save_checkpoint(
                best_f1_path,
                model,
                model_name,
                model_config,
                epoch,
                val_loss,
                val_metrics,
                features,
                seed,
            )

        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:03d} | "
            f"Train loss={train_loss:.4f} | "
            f"Val loss={val_loss:.4f} | "
            f"Val F1 class 0={val_metrics['f1_class0']:.4f} | "
            f"Val BA={val_metrics['balanced_accuracy']:.4f} | "
            f"Val AUC={val_metrics['roc_auc']:.4f}"
        )

        # -------------------------
        # Early stopping
        # -------------------------
        if epochs_without_improvement >= PATIENCE:

            print(f"Early stopping at epoch {epoch}")
            break

    # -------------------------
    # Save training history
    # -------------------------
    history_df = pd.DataFrame(history)

    history_df.to_csv(
        output_dir / "training_history.csv",
        index=False,
    )

    print(
        "\nBest validation F1 class 0:",
        best_f1_class0,
        "at epoch:",
        best_f1_epoch,
    )

    return history_df
