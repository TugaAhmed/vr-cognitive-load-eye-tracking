import numpy as np
import pandas as pd 

# features 
from sklearn.impute import SimpleImputer
from functools import partial
from sklearn.feature_selection import SelectPercentile, mutual_info_classif, f_classif 
from sklearn.base import BaseEstimator, TransformerMixin

from sklearn.ensemble import RandomForestClassifier , GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from wrapt import partial
from xgboost import XGBClassifier
from sklearn.svm import  SVC
from sklearn.linear_model import LogisticRegression


# evaluation
from sklearn.model_selection import StratifiedGroupKFold
import optuna
from sklearn.metrics import f1_score





class CorrelationFilter(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.9):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = pd.DataFrame(X)

        corr = X.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

        self.to_drop_ = [
            col for col in upper.columns
            if any(upper[col] > self.threshold)]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return X.drop(columns=self.to_drop_, errors="ignore")


def build_feature_selection(fs_type, trial , model_name , SEED=42 ):
    steps = []

    if "corr" in fs_type:
        thr = trial.suggest_float("corr_thr", 0.85, 0.99)
        steps.append(("corr", CorrelationFilter(threshold=thr)))

    if "mi" in fs_type:
        pct = trial.suggest_int("mi_pct", 10, 100, step=10)
        steps.append(("mi", SelectPercentile(partial(mutual_info_classif, random_state=SEED), percentile=pct)))

    if "anova" in fs_type:
        pct = trial.suggest_int("anova_pct", 20, 100, step=10)
        steps.append(("anova", SelectPercentile(f_classif, percentile=pct)))
    

    return steps



def build_model(model_name, trial , SEED=42):
    if model_name == "XGB":
        scale_pos_weight=trial.suggest_float("scale_pos_weight", 0.4, 1.0)
        return XGBClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 600),
            max_depth=trial.suggest_int("max_depth", 3, 8),
            learning_rate=trial.suggest_float("lr", 0.01, 0.2),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample", 0.6, 1.0),
            min_child_weight = trial.suggest_int("min_child_weight", 1, 10) ,
            gamma = trial.suggest_float("gamma", 0, 5) ,
            reg_alpha = trial.suggest_float("reg_alpha", 0, 1) ,
            reg_lambda = trial.suggest_float("reg_lambda", 0.5, 2) ,
            scale_pos_weight=scale_pos_weight,
            n_jobs=1,
            eval_metric="logloss" ,
            random_state=SEED, )


    elif model_name == "SVM":
        kernel=trial.suggest_categorical("kernel", ["rbf", "linear"])
        if kernel == "rbf":
            gamma = trial.suggest_float("gamma", 1e-4, 1, log=True)
        else:
            gamma = "scale"

        class_weight = trial.suggest_categorical("class_weight", [None, "balanced"])

        return SVC(
            C=trial.suggest_float("C", 0.1, 10),
            probability=True,
            random_state=SEED,
            kernel=kernel, 
            gamma=gamma, 
            class_weight=class_weight )

    elif model_name == "kNN":
        return KNeighborsClassifier(
            n_neighbors=trial.suggest_int("k", 3, 15) , 
            weights = trial.suggest_categorical("weights", ["uniform", "distance"]) , 
            metric = trial.suggest_categorical("metric", ["euclidean", "manhattan"])  ,   )

    elif model_name == "RandomForest":
        class_weight=trial.suggest_categorical("class_weight", [None, "balanced_subsample"])
        return RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 500),
            max_depth=trial.suggest_int("max_depth", 3, 15),
            min_samples_split = trial.suggest_int("min_samples_split", 2, 10) ,
            min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 5) ,
            max_features = trial.suggest_categorical("max_features", ["sqrt", "log2", None]) ,
            class_weight=class_weight,
            n_jobs=-1,
            random_state=SEED )


    elif model_name == "LogisticRegression":
        return LogisticRegression(
            C=trial.suggest_float("C", 0.01, 10),
            max_iter=500 ,
            penalty = trial.suggest_categorical("penalty", ["l2"]) ,
            solver = "lbfgs" ,
            class_weight = trial.suggest_categorical("class_weight", [None, "balanced"]) , 
            random_state=SEED)
    

    elif model_name == "GradientBoosting":
        return GradientBoostingClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 400),
            learning_rate=trial.suggest_float("lr", 0.01, 0.2),
            max_depth = trial.suggest_int("max_depth", 3, 6),
            min_samples_split = trial.suggest_int("min_samples_split", 2, 10),
            min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 5) ,
            subsample = trial.suggest_float("subsample", 0.6, 1.0),
            random_state=SEED )


# EVALUATION using F1 SCORE on class 0
def evaluate_model(pipeline, X, y, groups , trial, SEED = 42):
    threshold = trial.suggest_float("class0_threshold", 0.05, 0.95)
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED)

    scores = []

    for fold , (tr_idx, val_idx) in enumerate(cv.split(X, y, groups)):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        pipeline.fit(X_tr, y_tr)
        class0_col = list(pipeline.classes_).index(0)
        prob_class0 = pipeline.predict_proba(X_val)[:, class0_col]
        preds = np.where(prob_class0 >= threshold, 0, 1)
        
        score = f1_score(y_val, preds, pos_label=0)
        scores.append(score)
        # stop bad trail during CV
        trial.report(np.mean(scores), fold)
        # check if this trial worse than median of past trials
        if trial.should_prune():
            raise optuna.TrialPruned()
    return np.mean(scores)


