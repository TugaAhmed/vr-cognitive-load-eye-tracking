import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)



def calculate_metrics(y_true, probabilities, threshold=0.5):

    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, predictions),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),

        # Class-specific precision and recall
        "precision_class0": precision_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),

        "precision_class1": precision_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),

        "recall_class0": recall_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),

        "recall_class1": recall_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),

        # Class-specific F1
        "f1_class0": f1_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),

        "f1_class1": f1_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),

        "specificity": (
            tn / (tn + fp) if (tn + fp) else np.nan
        ),

        "roc_auc": (
            roc_auc_score(y_true, probabilities)
            if len(np.unique(y_true)) == 2 else np.nan
        ),

        "pr_auc": (
            average_precision_score(y_true, probabilities)
            if len(np.unique(y_true)) == 2 else np.nan
        ),
    }



def calculate_test_metrics(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "n_trials": len(y_true),

        "accuracy": accuracy_score(y_true, y_pred),

        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),

        "FPR": fp / (fp + tn) if (fp + tn) else np.nan,

        "TPR": tp / (tp + fn) if (tp + fn) else np.nan,

        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }




def calculate_task_metrics(test_predictions):

    task_results = []

    for task, group in test_predictions.groupby("task"):

        y_true = group["y_true"].to_numpy(dtype=int)
        y_pred = group["y_pred"].to_numpy(dtype=int)
        y_prob = group["y_probability"].to_numpy(dtype=float)

        # Class-wise recall
        class0_recall = recall_score(
            y_true, y_pred, pos_label=0, zero_division=0
        )

        class1_recall = recall_score(
            y_true, y_pred, pos_label=1, zero_division=0
        )

        # Class-wise F1
        f1_class0 = f1_score(
            y_true, y_pred, pos_label=0, zero_division=0
        )

        f1_class1 = f1_score(
            y_true, y_pred, pos_label=1, zero_division=0
        )

        # Always-class baselines
        pred_always0 = np.zeros_like(y_true)
        pred_always1 = np.ones_like(y_true)

        f1_always0 = f1_score(
            y_true, pred_always0,
            pos_label=0, zero_division=0
        )

        f1_always1 = f1_score(
            y_true, pred_always1,
            pos_label=1, zero_division=0
        )

        # ROC-AUC requires both classes
        if len(np.unique(y_true)) == 2:
            auc = roc_auc_score(y_true, y_prob)
        else:
            auc = np.nan

        metrics = {
            "task": task,
            "n": len(y_true),

            "n_class0": int(np.sum(y_true == 0)),
            "n_class1": int(np.sum(y_true == 1)),

            "accuracy": accuracy_score(y_true, y_pred),

            "balanced_accuracy":
                balanced_accuracy_score(y_true, y_pred),

            "macro_f1": f1_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            ),

            "class0_recall": class0_recall,
            "class1_recall": class1_recall,

            "f1_class0": f1_class0,
            "f1_class1": f1_class1,

            "f1_always0": f1_always0,
            "f1_always1": f1_always1,

            "roc_auc": auc,
        }

        task_results.append(metrics)

    return pd.DataFrame(task_results)




def calculate_participants_metrics(test_predictions):

    participant_results = []

    for participant, group in test_predictions.groupby("participant"):

        y_true = group["y_true"].to_numpy(dtype=int)
        y_pred = group["y_pred"].to_numpy(dtype=int)
        y_prob = group["y_probability"].to_numpy(dtype=float)

        # Class-wise recall
        class0_recall = recall_score(
            y_true, y_pred, pos_label=0, zero_division=0
        )

        class1_recall = recall_score(
            y_true, y_pred, pos_label=1, zero_division=0
        )

        # Class-wise F1
        f1_class0 = f1_score(
            y_true, y_pred, pos_label=0, zero_division=0
        )

        f1_class1 = f1_score(
            y_true, y_pred, pos_label=1, zero_division=0
        )

        # Always-class baselines
        pred_always0 = np.zeros_like(y_true)
        pred_always1 = np.ones_like(y_true)

        f1_always0 = f1_score(
            y_true, pred_always0,
            pos_label=0, zero_division=0
        )

        f1_always1 = f1_score(
            y_true, pred_always1,
            pos_label=1, zero_division=0
        )

        # ROC-AUC requires both classes
        if len(np.unique(y_true)) == 2:
            auc = roc_auc_score(y_true, y_prob)
        else:
            auc = np.nan

        metrics = {
            "participant": participant,
            "n": len(y_true),

            "n_class0": int(np.sum(y_true == 0)),
            "n_class1": int(np.sum(y_true == 1)),

            "accuracy": accuracy_score(y_true, y_pred),

            "balanced_accuracy":
                balanced_accuracy_score(y_true, y_pred),

            "macro_f1": f1_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            ),

            "class0_recall": class0_recall,
            "class1_recall": class1_recall,

            "f1_class0": f1_class0,
            "f1_class1": f1_class1,

            "f1_always0": f1_always0,
            "f1_always1": f1_always1,

            "roc_auc": auc,
        }

        participant_results.append(metrics)

    return pd.DataFrame(participant_results)
