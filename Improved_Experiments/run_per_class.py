
import numpy as np
import pandas as pd

from pipeline import CLASSES, RESULTS_DIR

SEEDS = [42, 123, 2026, 7, 99]

MODELS = [
    "RF_Balanced",
    "SVM_Balanced",
    "MLP_Standard",
    "RF_Reduced_73"
]

results = []

for model in MODELS:

    for seed in SEEDS:

        path = RESULTS_DIR / (
            f"{model}_Seed{seed}_Confusion_Matrix.csv"
        )

        cm = pd.read_csv(
            path,
            index_col=0
        ).loc[CLASSES, CLASSES].to_numpy()

        for i, name in enumerate(CLASSES):

            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp

            precision = (
                tp / (tp + fp)
                if tp + fp > 0 else 0
            )

            recall = (
                tp / (tp + fn)
                if tp + fn > 0 else 0
            )

            f1 = (
                2 * precision * recall /
                (precision + recall)
                if precision + recall > 0 else 0
            )

            results.append({
                "Model": model,
                "Seed": seed,
                "Class": name,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "True Positives": tp,
                "False Positives": fp,
                "False Negatives": fn,
                "Support": cm[i, :].sum()
            })

df = pd.DataFrame(results)

df.to_csv(
    RESULTS_DIR / "Per_Class_All_Seeds.csv",
    index=False
)

metrics = [
    "Precision",
    "Recall",
    "F1",
    "False Positives",
    "False Negatives"
]

summary = df.groupby(
    ["Model", "Class"],
    sort=False
)[metrics].agg(["mean", "std"])

summary.to_csv(
    RESULTS_DIR / "Per_Class_Mean_Std.csv"
)

print("\nPER-CLASS MEAN AND STANDARD DEVIATION")

print(summary.round(6).to_string())

print("\nAVERAGE PER-CLASS PERFORMANCE")

means = df.groupby(
    ["Model", "Class"],
    sort=False
)[metrics].mean()

means.to_csv(
    RESULTS_DIR / "Per_Class_Mean.csv"
)

print(means.round(6).to_string())

print("\nPer-class analysis completed successfully.")
