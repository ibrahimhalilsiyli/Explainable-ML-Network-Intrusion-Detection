
import time
import gc
import inspect
import pandas as pd

from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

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
gc.collect()

configs = [
    ("MLP_Standard_60", False)
]

results = []

for name, balanced in configs:

    print("\n" + "=" * 60)
    print("Training:", name, flush=True)
    print("=" * 60)

    model = MLPClassifier(
        hidden_layer_sizes=(100,),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        batch_size=512,
        max_iter=60,
        random_state=SEED,
        early_stopping=False,
        verbose=True
    )

    if balanced:
        if "sample_weight" not in inspect.signature(
            model.fit
        ).parameters:
            print("Sample weights are not supported.")
            print("Update scikit-learn before this experiment.")
            continue

        weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train
        )

    start = time.perf_counter()

    if balanced:
        model.fit(
            X_train,
            y_train,
            sample_weight=weights
        )
    else:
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
    print("Iterations:", model.n_iter_)
    print(report)

    results.append({
        "Model": name,
        "Seed": SEED,
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1,
        "Balanced Accuracy": balanced_acc,
        "Training Time": training_time,
        "Iterations": model.n_iter_
    })

    with open(
        RESULTS_DIR / f"{name}_Validation.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    del model, predictions

    if balanced:
        del weights

    gc.collect()

summary = pd.DataFrame(results)

summary.to_csv(
    RESULTS_DIR / "MLP_Additional_Tuning.csv",
    index=False
)

print("\nFinal MLP Validation Comparison:")
print(summary.to_string(index=False))

best = summary.loc[summary["Macro F1"].idxmax()]

print("\nBest MLP configuration:")
print(best.to_string())

print("\nMLP validation completed successfully.")
