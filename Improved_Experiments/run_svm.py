
import time
import gc
import pandas as pd

from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import SGDClassifier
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
    ("SVM_Balanced_50", 1.0, 100, 50, "balanced"),
    ("SVM_Balanced_100", 1.0, 100, 100, "balanced")
]


results = []

for name, gamma, components, iterations, weight in configs:

    print("\n" + "=" * 60)
    print("Training:", name, flush=True)
    print("=" * 60)

    start = time.perf_counter()

    rbf = RBFSampler(
        gamma=gamma,
        n_components=components,
        random_state=SEED
    )

    X_train_rbf = rbf.fit_transform(X_train)

    model = SGDClassifier(
        loss="hinge",
        max_iter=iterations,
        class_weight=weight,
        random_state=SEED,
        tol=1e-3
    )

    model.fit(X_train_rbf, y_train)

    training_time = time.perf_counter() - start

    del X_train_rbf
    gc.collect()

    X_val_rbf = rbf.transform(X_val)
    predictions = model.predict(X_val_rbf)

    accuracy = accuracy_score(y_val, predictions)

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
    print(report)

    results.append({
        "Model": name,
        "Seed": SEED,
        "Gamma": gamma,
        "Components": components,
        "Max Iterations": iterations,
        "Class Weight": str(weight),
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

    del X_val_rbf, rbf, model, predictions
    gc.collect()

summary = pd.DataFrame(results)

summary.to_csv(
    RESULTS_DIR / "SVM_Additional_Tuning.csv",
    index=False
)

print("\nFinal SVM Validation Comparison:")
print(summary.to_string(index=False))

best = summary.loc[summary["Macro F1"].idxmax()]

print("\nBest SVM configuration:")
print(best.to_string())

print("\nSVM validation completed successfully.")
