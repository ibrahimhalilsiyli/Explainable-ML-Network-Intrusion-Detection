
import time
import gc
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    matthews_corrcoef
)

from pipeline import (
    load_dataset,
    prepare_split,
    CLASSES,
    RESULTS_DIR
)

SEEDS = [42, 123, 2026, 7, 99]

REMOVE_FEATURES = [
    "Avg Bwd Segment Size",
    "Avg Fwd Segment Size",
    "Subflow Fwd Packets",
    "Subflow Bwd Packets"
]

X, y = load_dataset()

print("\nOriginal features:", X.shape[1])

X = X.drop(columns=REMOVE_FEATURES)

print("Remaining features:", X.shape[1])
print("Removed features:", REMOVE_FEATURES)

results = []

for seed in SEEDS:

    print("\n" + "=" * 60)
    print("RF Reduced - Seed:", seed, flush=True)
    print("=" * 60)

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = prepare_split(X, y, seed=seed)

    del X_val, y_val
    gc.collect()

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1
    )

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    predictions = model.predict(X_test)

    result = {
        "Model": "RF_Reduced_73",
        "Seed": seed,
        "Features": X.shape[1],
        "Accuracy": accuracy_score(
            y_test, predictions
        ),
        "Macro F1": f1_score(
            y_test, predictions, average="macro"
        ),
        "Weighted F1": f1_score(
            y_test, predictions, average="weighted"
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "MCC": matthews_corrcoef(
            y_test, predictions
        ),
        "Training Time": training_time
    }

    results.append(result)

    print("\nTEST RESULTS")

    for key, value in result.items():
        print(key, ":", value)

    report = classification_report(
        y_test,
        predictions,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        digits=6,
        zero_division=0
    )

    print(report)

    prefix = f"RF_Reduced_73_Seed{seed}"

    with open(
        RESULTS_DIR / f"{prefix}_Test_Report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=list(range(len(CLASSES)))
    )

    pd.DataFrame(
        cm,
        index=CLASSES,
        columns=CLASSES
    ).to_csv(
        RESULTS_DIR / f"{prefix}_Confusion_Matrix.csv"
    )

    pd.DataFrame(results).to_csv(
        RESULTS_DIR / "RF_Reduced_All_Seeds.csv",
        index=False
    )

    del model, predictions
    del X_train, X_test, y_train, y_test
    gc.collect()

summary = pd.DataFrame(results)

metrics = [
    "Accuracy",
    "Macro F1",
    "Weighted F1",
    "Balanced Accuracy",
    "MCC",
    "Training Time"
]

statistics = summary[metrics].agg(
    ["mean", "std"]
)

statistics.to_csv(
    RESULTS_DIR / "RF_Reduced_Mean_Std.csv"
)

print("\nFINAL REDUCED RF RESULTS")
print(summary.to_string(index=False))

print("\nMEAN AND STANDARD DEVIATION")
print(statistics.to_string())

# Compare with the previous 77-feature RF

baseline = pd.read_csv(
    RESULTS_DIR / "Final_All_Seeds.csv"
)

baseline = baseline[
    baseline["Model"] == "RF_Balanced"
]

comparison = baseline.merge(
    summary,
    on="Seed",
    suffixes=("_77", "_73")
)

for metric in metrics:

    comparison[f"{metric}_Difference"] = (
        comparison[f"{metric}_73"]
        - comparison[f"{metric}_77"]
    )

comparison.to_csv(
    RESULTS_DIR / "RF_77_vs_73_Comparison.csv",
    index=False
)

print("\nRF 77 vs RF 73")

print(
    comparison[[
        "Seed",
        "Macro F1_77",
        "Macro F1_73",
        "Macro F1_Difference",
        "Training Time_77",
        "Training Time_73"
    ]].to_string(index=False)
)

print("\nAVERAGE DIFFERENCES")

for metric in metrics:
    print(
        metric,
        ":",
        comparison[f"{metric}_Difference"].mean()
    )

print("\nRedundancy removal experiment completed.")
