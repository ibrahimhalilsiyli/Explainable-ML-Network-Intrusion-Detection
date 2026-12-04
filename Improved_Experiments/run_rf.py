
import time
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report
)

from pipeline import (
    load_dataset,
    prepare_split,
    CLASSES,
    RESULTS_DIR
)

SEED = 42

X, y = load_dataset()

(
    X_train, X_val, X_test,
    y_train, y_val, y_test
) = prepare_split(X, y, seed=SEED)

del X, y, X_test, y_test

results = []

for name, weight in [
    ("RF_Standard", None),
    ("RF_Balanced", "balanced")
]:

    print("\n" + "=" * 60)
    print("Training:", name, flush=True)
    print("=" * 60)

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=2,
        class_weight=weight,
        random_state=SEED,
        n_jobs=-1
    )

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    predictions = model.predict(X_val)

    accuracy = accuracy_score(
        y_val, predictions
    )

    macro_f1 = f1_score(
        y_val, predictions, average="macro"
    )

    weighted_f1 = f1_score(
        y_val, predictions, average="weighted"
    )

    balanced_acc = balanced_accuracy_score(
        y_val, predictions
    )

    report = classification_report(
        y_val,
        predictions,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        digits=4,
        zero_division=0
    )

    print("\nValidation Results")
    print("Accuracy:", accuracy)
    print("Macro F1:", macro_f1)
    print("Weighted F1:", weighted_f1)
    print("Balanced Accuracy:", balanced_acc)
    print("Training Time:", training_time)
    print("\n", report)

    results.append({
        "Model": name,
        "Seed": SEED,
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1,
        "Balanced Accuracy": balanced_acc,
        "Training Time": training_time
    })

    with open(
        RESULTS_DIR / f"{name}_Validation.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    del model

summary = pd.DataFrame(results)

summary.to_csv(
    RESULTS_DIR / "RF_Validation_Comparison.csv",
    index=False
)

print("\nFinal Validation Comparison:")
print(summary.to_string(index=False))

print("\nRF validation completed successfully.")
