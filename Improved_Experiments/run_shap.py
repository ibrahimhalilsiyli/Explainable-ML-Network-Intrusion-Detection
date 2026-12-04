
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.ensemble import RandomForestClassifier

from pipeline import (
    load_dataset,
    prepare_split,
    CLASSES,
    RESULTS_DIR
)

SEED = 42

X, y = load_dataset()

features = X.columns.tolist()

(
    X_train, X_val, X_test,
    y_train, y_val, y_test
) = prepare_split(X, y, seed=SEED)

del X, y, X_val, X_test, y_val, y_test

print("\nTraining RF Balanced...", flush=True)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=2,
    class_weight="balanced",
    random_state=SEED,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("\nPreparing balanced SHAP samples...")

rng = np.random.default_rng(SEED)

y_array = np.asarray(y_train)

sample_size = min(
    np.sum(y_array == i)
    for i in range(len(CLASSES))
)

selected_indices = []

for i, name in enumerate(CLASSES):

    indices = np.flatnonzero(y_array == i)

    selected = rng.choice(
        indices,
        size=sample_size,
        replace=False
    )

    selected_indices.extend(selected)

    print(name, ":", len(selected))

X_shap = pd.DataFrame(
    X_train[selected_indices],
    columns=features
)

y_shap = y_array[selected_indices]

print("\nSHAP sample shape:", X_shap.shape)

print("\nCalculating SHAP values...", flush=True)

start = time.perf_counter()

explainer = shap.TreeExplainer(model)

shap_values = explainer(X_shap)

values = shap_values.values

print("SHAP values shape:", values.shape)

print(
    "SHAP calculation time:",
    time.perf_counter() - start
)

# Overall feature importance

overall_importance = np.abs(values).mean(
    axis=(0, 2)
)

ranking = pd.DataFrame({
    "Feature": features,
    "SHAP Importance": overall_importance
}).sort_values(
    "SHAP Importance",
    ascending=False
)

ranking.to_csv(
    RESULTS_DIR / "Balanced_SHAP_Ranking.csv",
    index=False
)

print("\nOverall Top 15 Features:")
print(ranking.head(15).to_string(index=False))

# Class-specific feature importance

class_results = {}

for i, name in enumerate(CLASSES):

    mask = y_shap == i

    importance = np.abs(
        values[mask, :, i]
    ).mean(axis=0)

    class_ranking = pd.Series(
        importance,
        index=features
    ).sort_values(ascending=False)

    class_results[name] = (
        class_ranking.head(5).index.tolist()
    )

    print("\nTop 5 Features:", name)
    print(class_ranking.head(5))

    class_ranking.to_csv(
        RESULTS_DIR /
        f"SHAP_Class_{i}_Ranking.csv",
        header=["SHAP Importance"]
    )

class_table = pd.DataFrame(
    class_results,
    index=range(1, 6)
)

class_table.to_csv(
    RESULTS_DIR / "Balanced_SHAP_Class_Top5.csv",
    index_label="Rank"
)

# Overall SHAP bar chart

top15 = ranking.head(15).sort_values(
    "SHAP Importance"
)

plt.figure(figsize=(11, 8))

plt.barh(
    top15["Feature"],
    top15["SHAP Importance"],
    color="steelblue"
)

plt.xlabel("Mean Absolute SHAP Value")
plt.title("Top 15 Features - Balanced SHAP")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "Balanced_SHAP_Top15.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nClass-specific Top 5 Table:")
print(class_table.to_string())

print("\nBalanced SHAP completed successfully.")
