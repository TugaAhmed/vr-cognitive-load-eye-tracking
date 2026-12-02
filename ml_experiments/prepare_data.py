import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def load_datasets(data_dir):
    DATA_DIR = data_dir

    restorer = pd.read_pickle(DATA_DIR / "restorer" / "restorer_features.pkl")
    formfusion = pd.read_pickle(DATA_DIR / "formfusion" / "formfusion_features.pkl")
    colorcraze = pd.read_pickle(DATA_DIR / "colorcraze" / "colorcraze_features.pkl")

    restorer["task"] = "restorer"
    formfusion["task"] = "formfusion"
    colorcraze["task"] = "colorcraze"

    df = pd.concat([restorer, formfusion, colorcraze], ignore_index=True)
    return df


def group_train_test_split(df, test_size, seed):
    X = df.drop(columns=["accuracy"])
    y = df["accuracy"]
    groups = df["participant_id"]

    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=seed
    )

    train_idx, test_idx = next(gss.split(X, y, groups))

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    return train_df, test_df, groups.iloc[train_idx]

