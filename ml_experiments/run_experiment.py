import os
from pathlib import Path
import sys

project_path = str(Path().resolve().parents[0])
sys.path.append(project_path)
from configs import configs

import random
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt 
import optuna
import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from optuna.pruners import MedianPruner

from prepare_data import load_datasets 
from build_experiment import build_feature_selection  , build_model , evaluate_model

from sklearn.metrics import (
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


# =========================
# Reproducibility 
# =========================
SEED = configs.RANDOM_SEED
np.random.seed(SEED)
random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


# =========================
# Load Data
# =========================
DATA_DIR = configs.EXTRACTED_FEATURES
RESULT_DIR = "results"

data = load_datasets(data_dir=DATA_DIR)


# =========================
# Manual participant split
# =========================

TEST_PARTICIPANTS = configs.TEST_PARTICIPANTS

train_df = data[~data["participant_id"].isin(TEST_PARTICIPANTS)].copy()
test_df  = data[data["participant_id"].isin(TEST_PARTICIPANTS)].copy()

# groups ONLY for training CV
train_groups = train_df["participant_id"]


# save test task and participant_id to perform per_task and per_participant testing scores
test_task = test_df["task"].copy()
test_participant= test_df["participant_id"].copy()


# drop cols from train and test data 
duration_cols = configs.DROP_COLS
drop_cols = ["participant_id", "level" , "level_duration" , "task"] + duration_cols
train_df = train_df.drop(columns=drop_cols, errors="ignore")
test_df = test_df.drop(columns=drop_cols, errors="ignore")


X = train_df.drop(columns=["accuracy"])
y = train_df["accuracy"]
X_test = test_df.drop(columns=["accuracy"])
y_test = test_df["accuracy"]


EXPERIMENTS =  configs.EXPERIMENTS


def compute_metrics(y_true, y_pred, y_prob_class0):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "class0_recall": recall_score(y_true, y_pred, pos_label=0),
        "class1_recall": recall_score(y_true, y_pred, pos_label=1),
        "f1_class0": f1_score(y_true, y_pred, pos_label=0),
        "f1_class1": f1_score(y_true, y_pred, pos_label=1),
        "f1_always0": f1_score(y_true, np.zeros_like(y_true), pos_label=0),
        "f1_always1": f1_score(y_true, np.ones_like(y_true), pos_label=1),
        "auc_class0": roc_auc_score((y_true == 0).astype(int), y_prob_class0)
    }

def per_task_evaluation(results_df):
    task_results = []
    for t in results_df["task"].unique():
        df_t = results_df[results_df["task"] == t]
        metrics = compute_metrics(
            df_t["y_true"],
            df_t["y_pred"],
            df_t["y_prob_class0"])

        metrics["task"] = t
        metrics["n"] = len(df_t)
        task_results.append(metrics)

    return pd.DataFrame(task_results)

def per_participant_evaluation(results_df):
    participant_results = []
    for p in results_df["participant"].unique():
        df_p = results_df[results_df["participant"] == p]

        metrics = compute_metrics(
            df_p["y_true"],
            df_p["y_pred"],
            df_p["y_prob_class0"]
        )

        metrics["participant"] = p
        metrics["n"] = len(df_p)

        participant_results.append(metrics)

    return pd.DataFrame(participant_results)


def plot_task_results(task_df, model_dir, model_name, fs_type):
    
    metrics = [
        "f1_class0", "accuracy", "recall_class0", "recall_class1",
        "f1_class1", "f1_always0", "f1_always1", "auc_class0"
    ]

    # Keep only existing metrics
    metrics = [m for m in metrics if m in task_df.columns]

    # 🔹 reshape dataframe
    df_melt = task_df.melt(
        id_vars=["task"],
        value_vars=metrics,
        var_name="metric",
        value_name="value"
    )

    plt.figure(figsize=(12, 6))

    ax = sns.barplot(
        data=df_melt,
        x="task",
        y="value",
        hue="metric"
    )

    # 🔹 add values above bars
    for p in ax.patches:
        height = p.get_height()
        if not np.isnan(height):
            ax.annotate(f"{height:.2f}",
                        (p.get_x() + p.get_width()/2., height),
                        ha='center', va='bottom', fontsize=7)

    plt.title(f"All Metrics per Task for {model_name} with {fs_type}")
    plt.xticks(rotation=20)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    save_path = os.path.join(model_dir, f"{model_name}_{fs_type}_task_all_metrics.png")
    plt.savefig(save_path)
    plt.close()



def plot_participant_results(part_df, model_dir , model_name, fs_type):

    metrics = [
        "f1_class0", "accuracy", "recall_class0", "recall_class1",
        "f1_class1", "f1_always0", "f1_always1", "auc_class0"
    ]

    metrics = [m for m in metrics if m in part_df.columns]

    # 🔹 reshape
    df_melt = part_df.melt(
        id_vars=["participant"],
        value_vars=metrics,
        var_name="metric",
        value_name="value" )

    plt.figure(figsize=(16, 6))
    ax = sns.barplot(
        data=df_melt,
        x="participant",
        y="value",
        hue="metric" )

    # 🔹 values above bars
    for p in ax.patches:
        height = p.get_height()
        if not np.isnan(height):
            ax.annotate(f"{height:.2f}",
                        (p.get_x() + p.get_width()/2., height),
                        ha='center', va='bottom', fontsize=6)

    plt.title(f"All Metrics per Participant for {model_name} with {fs_type}")
    plt.xticks(rotation=45)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    save_path = os.path.join(model_dir, f"{model_name}_{fs_type}_participant_all_metrics.png")
    plt.savefig(save_path)
    plt.close()





def build_pipeline(model_name, fs_steps, model):
    steps = []

    # 1. Imputer 
    steps.append(("imputer", SimpleImputer(strategy="constant", fill_value=0 )))

    # 2.  scaler
    steps.append(("scaler", StandardScaler()))

    # 3. Feature selection steps
    steps.extend(fs_steps)

    # 4. Model
    steps.append(("model", model))

    return Pipeline(steps)

# for each experiment
for model_name, fs_list in EXPERIMENTS.items():
    exp_name =  model_name + "_new_data_no_balance_class_weight_zero_constant_nan_f1_score_threshold"
    MODEL_DIR = os.path.join(RESULT_DIR, model_name)
    os.makedirs(MODEL_DIR, exist_ok=True)
    # will be used to store model scores across features 
    model_scores_results  = []

    # create a new experiment 
    mlflow.set_experiment(exp_name)
    # for each parent run 
    for fs_type in fs_list:
        parent_run_name = f"model {model_name} -  fs {fs_type}"
        with mlflow.start_run(run_name=f"model={model_name} , FS={fs_type}") as parent_run:
            # log parent run settings (for each feature selection in a model )
            mlflow.log_param("model", model_name)
            mlflow.log_param("feature_selection", fs_type)
            mlflow.log_param("dataset", f"low_pass cutoff={configs.LOWPASS_CUTOFF} , order=2 , nyquist = 0.5")
            mlflow.log_param("imbalance_method", "None + class weight")
            mlflow.log_param("imputer", "constant_0")
            mlflow.log_param("Number of Trials", configs.TRIALS_NO)

            # =========================
            # Optuna Objective
            # =========================
            def objective(trial):
                parent_run = mlflow.active_run()
                # create child run under parent run (for each trial )
                with mlflow.start_run(
                    nested=True , 
                    run_name=f"optuna_trial_{trial.number}" , 
                    parent_run_id=parent_run.info.run_id if parent_run else None) as child_run:
                    fs_steps = build_feature_selection(fs_type, trial, model_name, SEED)
                    model = build_model(model_name, trial , SEED)
                    pipeline = build_pipeline(model_name, fs_steps, model)
                    score = evaluate_model(pipeline, X, y, train_groups, trial, SEED)
                    # log current child run (for each trial )
                    mlflow.log_params(trial.params)

                    # optimize based on f1-score (for class 0) and log accuracy as well
                    mlflow.log_metric("f1_score", score) 

                    # Make it easy to retrieve the best-performing child run later
                    trial.set_user_attr("run_id", child_run.info.run_id)

                    return score

            # =========================
            # Run Optimization
            # =========================
            
            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=SEED) ,
                pruner=MedianPruner(n_startup_trials=30, 
                                    n_warmup_steps=2 
                                    ) )
            # run 300 trials 
            study.optimize(objective, n_trials= configs.TRIALS_NO)
            # use best model on test set 
            best_trial = study.best_trial

            # ===================================================
            # Log Best trial params , model and scores on test set  
            # ==================================================
            
            best_model = build_model(model_name, best_trial , SEED)
            best_fs = build_feature_selection(fs_type, best_trial , model_name, SEED)

            pipeline = build_pipeline(model_name, best_fs, best_model)
            pipeline.fit(X, y)

            # use best threshold for best accuracy 
            threshold = best_trial.params["class0_threshold"]
            class0_col = list(pipeline.classes_).index(0)
            y_prob_class0 = pipeline.predict_proba(X_test)[:, class0_col]
            y_pred = np.where(y_prob_class0 >= threshold, 0, 1)

            report = classification_report(y_test,y_pred,output_dict=True)
            flat_metrics = {}
            for label, metrics in report.items():
                if isinstance(metrics, dict):
                    for metric_name, value in metrics.items():
                        flat_metrics[f"{label}_{metric_name}"] = value
                else:
                    flat_metrics[label] = metrics

            for key, value in flat_metrics.items():
                mlflow.log_metric(key, value)   


            auc = roc_auc_score((y_test == 0).astype(int), y_prob_class0)
            cm = confusion_matrix(y_test, y_pred)
            row = {
                "model": model_name,
                "fs_type": fs_type,
                "best_cv_f1": study.best_value,
                "test_auc": auc}
            row.update({f"test_{k}": v for k, v in flat_metrics.items()})
            model_scores_results.append(row)

            # log best trial params
            mlflow.log_params(study.best_params)
            mlflow.log_param("best_model_type", model_name)
            mlflow.log_param("best_fs_type", fs_type)   

            # log best trial score during cross validation
            mlflow.log_metric("best_f1_score_cross_validation", study.best_value)
            # log the best model train on full training set (X,y)
            mlflow.sklearn.log_model(pipeline, "model")
            # log best model score on testing set 
            mlflow.log_metric("test_auc", auc)
            

            cm_path = os.path.join(MODEL_DIR,  f"confusion_matrix_{model_name}_{fs_type}.png")
            plt.figure()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            plt.title(f"Confusion Matrix using {model_name} with {fs_type}")
            plt.savefig(cm_path)
            plt.close()

            mlflow.log_artifact(cm_path)


            # per participant and per task evaluation
            results_df = pd.DataFrame({
                "y_true": y_test.values,
                "y_pred": y_pred,
                "y_prob_class0": y_prob_class0,
                "task": test_task.values,
                "participant": test_participant.values
            })

            task_results_df = per_task_evaluation(results_df)
            participant_results_df = per_participant_evaluation(results_df)
            task_csv_path = os.path.join(MODEL_DIR, f"{fs_type}_task_results.csv")
            participant_csv_path = os.path.join(MODEL_DIR, f"{fs_type}_participant_results.csv")
            task_results_df.to_csv(task_csv_path, index=False)
            participant_results_df.to_csv(participant_csv_path, index=False)


            plot_task_results(task_results_df, model_dir= MODEL_DIR ,model_name= model_name, fs_type=fs_type)
            plot_participant_results(participant_results_df, model_dir= MODEL_DIR , model_name= model_name, fs_type=fs_type)
            print(f"{model_name} | {fs_type} | Best:", study.best_value)
    
    results_df = pd.DataFrame(model_scores_results)
    csv_path = os.path.join(MODEL_DIR, f"{model_name}_summary.csv")
    results_df.to_csv(csv_path, index=False)