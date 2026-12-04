
import time
import gc
import numpy as np
import pandas as pd
import shap

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    classification_report,
    confusion_matrix
)

from pipeline import (
    load_dataset,
    prepare_split,
    CLASSES,
    RESULTS_DIR
)

SEEDS = [42, 123, 2026, 7, 99]

X, y = load_dataset()

features = X.columns.tolist()

results = []
rankings = []


def create_rf(seed):

    return RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1
    )


for seed in SEEDS:

    print("\n" + "=" * 60)
    print("SEED:", seed, flush=True)
    print("=" * 60)

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = prepare_split(X, y, seed=seed)

    del X_val, y_val
    gc.collect()

    # Train full RF for SHAP ranking

    print("\nTraining full RF for SHAP...", flush=True)

    selection_start = time.perf_counter()

    full_model = create_rf(seed)

    full_model.fit(X_train, y_train)

    # Balanced SHAP sampling

    rng = np.random.default_rng(seed)

    y_array = np.asarray(y_train)

    sample_size = min(
        np.sum(y_array == i)
        for i in range(len(CLASSES))
    )

    selected_indices = []

    for i in range(len(CLASSES)):

        indices = np.flatnonzero(y_array == i)

        selected = rng.choice(
            indices,
            size=sample_size,
            replace=False
        )

        selected_indices.extend(selected)

    X_shap = X_train[selected_indices]

    explainer = shap.TreeExplainer(full_model)

    values = explainer(X_shap).values

    importance = np.abs(values).mean(
        axis=(0, 2)
    )

    ranking = pd.DataFrame({
        "Feature": features,
        "SHAP Importance": importance
    }).sort_values(
        "SHAP Importance",
        ascending=False
    )

    ranking["Seed"] = seed

    ranking["Rank"] = np.arange(
        1, len(features) + 1
    )

    rankings.append(ranking)

    ranking.to_csv(
        RESULTS_DIR /
        f"SHAP_Ranking_Seed{seed}.csv",
        index=False
    )

    shap_features = ranking.head(15)[
        "Feature"
    ].tolist()

    shap_indices = [
        features.index(feature)
        for feature in shap_features
    ]

    selection_time = (
        time.perf_counter() - selection_start
    )

    print("\nSHAP Top 15:")
    print(ranking.head(15).to_string(index=False))

    del full_model, explainer, values, X_shap
    gc.collect()

    configs = [
        ("RF_First15", list(range(15))),
        ("RF_SHAP15", shap_indices)
    ]

    for name, indices in configs:

        print("\nTraining:", name, flush=True)

        model = create_rf(seed)

        X_train_selected = X_train[:, indices]
        X_test_selected = X_test[:, indices]

        start = time.perf_counter()

        model.fit(X_train_selected, y_train)

        training_time = time.perf_counter() - start

        predictions = model.predict(
            X_test_selected
        )

        feature_selection_time = (
            selection_time
            if name == "RF_SHAP15"
            else 0.0
        )

        result = {
            "Model": name,
            "Seed": seed,
            "Features": len(indices),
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
            "Training Time": training_time,
            "Feature Selection Time": feature_selection_time,
            "Total Model Preparation Time": (
                training_time + feature_selection_time
            )
        }

        results.append(result)

        print("\nTEST RESULTS")

        for key, value in result.items():
            print(key, ":", value)

        prefix = f"{name}_Seed{seed}"

        report = classification_report(
            y_test,
            predictions,
            labels=list(range(len(CLASSES))),
            target_names=CLASSES,
            digits=6,
            zero_division=0
        )

        print(report)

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
            RESULTS_DIR /
            f"{prefix}_Confusion_Matrix.csv"
        )

        pd.DataFrame({
            "Feature": [
                features[i] for i in indices
            ]
        }).to_csv(
            RESULTS_DIR /
            f"{prefix}_Selected_Features.csv",
            index=False
        )

        pd.DataFrame(results).to_csv(
            RESULTS_DIR /
            "Feature_Selection_All_Seeds.csv",
            index=False
        )

        del model, predictions
        del X_train_selected, X_test_selected
        gc.collect()

    del X_train, X_test, y_train, y_test
    gc.collect()

summary = pd.DataFrame(results)

metrics = [
    "Accuracy",
    "Macro F1",
    "Weighted F1",
    "Balanced Accuracy",
    "MCC",
    "Training Time",
    "Feature Selection Time",
    "Total Model Preparation Time"
]

statistics = summary.groupby("Model")[
    metrics
].agg(["mean", "std"])

statistics.to_csv(
    RESULTS_DIR /
    "Feature_Selection_Mean_Std.csv"
)

# SHAP ranking stability

all_rankings = pd.concat(
    rankings,
    ignore_index=True
)

all_rankings.to_csv(
    RESULTS_DIR /
    "SHAP_All_Seeds_Rankings.csv",
    index=False
)

stability = (
    all_rankings[all_rankings["Rank"] <= 15]
    .groupby("Feature")
    .agg(
        Top15_Count=("Seed", "nunique"),
        Mean_Rank=("Rank", "mean")
    )
    .sort_values(
        ["Top15_Count", "Mean_Rank"],
        ascending=[False, True]
    )
)

stability.to_csv(
    RESULTS_DIR /
    "SHAP_Ranking_Stability.csv"
)

print("\nFINAL FEATURE SELECTION RESULTS")
print(summary.to_string(index=False))

print("\nMEAN AND STANDARD DEVIATION")
print(statistics.to_string())

print("\nSHAP RANKING STABILITY")
print(stability.to_string())

print("\nFeature selection completed successfully.")
