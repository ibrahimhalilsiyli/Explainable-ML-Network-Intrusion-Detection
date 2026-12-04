
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MaxAbsScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "CICIDS2017"
RESULTS_DIR = BASE_DIR / "Results"

RESULTS_DIR.mkdir(exist_ok=True)

SEEDS = [42, 123, 2026, 7, 99]

CLASSES = [
    "BENIGN",
    "PortScan",
    "DoS/DDoS",
    "Brute Force",
    "Web Attack",
    "Bot",
    "Infiltration"
]


def group_label(label):
    label = str(label).strip()
    lower = label.lower()

    if lower == "benign":
        return "BENIGN"

    if lower == "portscan":
        return "PortScan"

    if lower.startswith(("dos", "ddos")) or lower == "heartbleed":
        return "DoS/DDoS"

    if lower in ["ftp-patator", "ssh-patator"]:
        return "Brute Force"

    if lower.startswith("web attack"):
        return "Web Attack"

    if lower == "bot":
        return "Bot"

    if lower == "infiltration":
        return "Infiltration"

    raise ValueError(f"Unknown label: {label}")


def load_dataset():
    files = sorted(DATA_DIR.glob("*.csv"))

    if len(files) != 8:
        raise ValueError(
            f"Expected 8 CSV files, found {len(files)}"
        )

    frames = []

    for file in files:
        print(f"Loading: {file.name}", flush=True)

        frame = pd.read_csv(file, low_memory=False)
        frame.columns = frame.columns.str.strip()

        frames.append(frame)

    df = pd.concat(frames, ignore_index=True)
    del frames

    print("\nOriginal shape:", df.shape)

    print("\nOriginal class distribution:")
    print(df["Label"].value_counts())

    df["Label"] = df["Label"].map(group_label)

    # Remove the repeated header-length column.
    if "Fwd Header Length.1" in df.columns:
        df = df.drop(columns=["Fwd Header Length.1"])

    features = df.columns.drop("Label").tolist()

    df[features] = df[features].apply(
        pd.to_numeric, errors="raise"
    )

    # Remove rows containing invalid numerical values.
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    before = len(df)
    df.dropna(inplace=True)

    print("\nInvalid rows removed:", before - len(df))

    before = len(df)
    df.drop_duplicates(inplace=True)

    print("Duplicate rows removed:", before - len(df))

    df.reset_index(drop=True, inplace=True)

    print("\nCleaned shape:", df.shape)
    print("Number of features:", len(features))

    print("\nCleaned class distribution:")
    print(df["Label"].value_counts())

    X = df[features].astype(np.float32)
    y = df["Label"].map(
        {name: i for i, name in enumerate(CLASSES)}
    ).astype(np.int32)

    return X, y


def prepare_split(X, y, seed=42):

    # Reserve 30% for final testing.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=seed,
        stratify=y
    )

    # Split the remaining 70% into 60% train
    # and 10% validation.
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=1 / 7,
        random_state=seed,
        stratify=y_dev
    )

    # Fit the scaler using training data only.
    scaler = MaxAbsScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    )


if __name__ == "__main__":

    X, y = load_dataset()

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = prepare_split(X, y, seed=42)

    print("\nTraining shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Testing shape:", X_test.shape)

    distribution = pd.DataFrame({
        "Train": y_train.value_counts(),
        "Validation": y_val.value_counts(),
        "Test": y_test.value_counts()
    }).reindex(range(len(CLASSES)))

    distribution.index = CLASSES

    print("\nClass distribution by split:")
    print(distribution)

    distribution.to_csv(
        RESULTS_DIR / "Class_Distribution_Seed42.csv"
    )

    print("\nPreprocessing completed successfully.")
