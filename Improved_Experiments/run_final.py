
import time
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    matthews_corrcoef
)

from pipeline import (
    load_dataset,
    prepare_split,
    CLASSES,
    RESULTS_DIR
)

SEEDS = [42, 123, 2026, 7, 99]

X, y = load_dataset()

results = []

for seed in SEEDS:

    print("\n" + "=" * 70)
    print("RANDOM SEED:", seed, flush=True)
    print("=" * 70)

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = prepare_split(X, y, seed=seed)

    del X_val, y_val
    gc.collect()

    models = {
        "RF_Balanced": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1
        ),

        "SVM_Balanced": SGDClassifier(
            loss="hinge",
            max_iter=50,
            class_weight="balanced",
            random_state=seed,
            tol=1e-3
        ),

        "MLP_Standard": MLPClassifier(
            hidden_layer_sizes=(100,),
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            batch_size=512,
            max_iter=30,
            random_state=seed,
            early_stopping=False
        )
    }

    for name, model in models.items():

        print("\nTraining:", name, flush=True)

        start = time.perf_counter()

        if name == "SVM_Balanced":

            rbf = RBFSampler(
                gamma=1.0,
                n_components=100,
                random_state=seed
            )

            X_train_rbf = rbf.fit_transform(X_train)

            model.fit(X_train_rbf, y_train)

            training_time = time.perf_counter() - start

            del X_train_rbf
            gc.collect()

            X_test_rbf = rbf.transform(X_test)

            predictions = model.predict(X_test_rbf)

            del X_test_rbf, rbf

        else:

            model.fit(X_train, y_train)

            training_time = time.perf_counter() - start

            predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test, predictions
        )

        macro_f1 = f1_score(
            y_test, predictions, average="macro"
        )

        weighted_f1 = f1_score(
            y_test, predictions, average="weighted"
        )

        balanced_acc = balanced_accuracy_score(
            y_test, predictions
        )

        mcc = matthews_corrcoef(
            y_test, predictions
        )

        report = classification_report(
            y_test,
            predictions,
            labels=list(range(len(CLASSES))),
            target_names=CLASSES,
            digits=4,
            zero_division=0
        )

        print("\nTEST RESULTS")
        print("Seed:", seed)
        print("Model:", name)
        print("Accuracy:", accuracy)
        print("Macro F1:", macro_f1)
        print("Weighted F1:", weighted_f1)
        print("Balanced Accuracy:", balanced_acc)
        print("MCC:", mcc)
        print("Training Time:", training_time)
        print(report)

        results.append({
            "Model": name,
            "Seed": seed,
            "Accuracy": accuracy,
            "Macro F1": macro_f1,
            "Weighted F1": weighted_f1,
            "Balanced Accuracy": balanced_acc,
            "MCC": mcc,
            "Training Time": training_time
        })

        prefix = f"{name}_Seed{seed}"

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

        if seed == 42:

            for normalize in [None, "true"]:

                matrix = confusion_matrix(
                    y_test,
                    predictions,
                    labels=list(range(len(CLASSES))),
                    normalize=normalize
                )

                fig, ax = plt.subplots(figsize=(10, 8))

                display = ConfusionMatrixDisplay(
                    confusion_matrix=matrix,
                    display_labels=CLASSES
                )

                display.plot(
                    ax=ax,
                    cmap="Blues",
                    xticks_rotation=45,
                    values_format=(
                        "d" if normalize is None else ".2f"
                    )
                )

                suffix = (
                    "Counts" if normalize is None
                    else "Normalized"
                )

                ax.set_title(f"{name} - {suffix}")

                plt.tight_layout()

                plt.savefig(
                    RESULTS_DIR /
                    f"{prefix}_CM_{suffix}.png",
                    dpi=200,
                    bbox_inches="tight"
                )

                plt.close(fig)

        pd.DataFrame(results).to_csv(
            RESULTS_DIR / "Final_All_Seeds.csv",
            index=False
        )

        del predictions
        gc.collect()

    del models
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

statistics = summary.groupby("Model")[metrics].agg(
    ["mean", "std"]
)

statistics.to_csv(
    RESULTS_DIR / "Final_Mean_Std.csv"
)

print("\n" + "=" * 70)
print("FINAL RESULTS - ALL SEEDS")
print("=" * 70)

print(summary.to_string(index=False))

print("\nMEAN AND STANDARD DEVIATION")
print(statistics.to_string())

print("\nFinal testing completed successfully.")
