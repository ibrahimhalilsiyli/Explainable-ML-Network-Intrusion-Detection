import time
import gc
import pandas as pd

from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score
)

from pipeline import (
    load_dataset,
    prepare_split,
    RESULTS_DIR
)

SEED = 42

X, y = load_dataset()

(
    X_train, X_val, X_test,
    y_train, y_val, y_test
) = prepare_split(X, y, seed=SEED)

del X_test, y_test
gc.collect()

results = []

for gamma in [0.01, 0.1, 1.0]:

    for components in [100, 500]:

        print("\n" + "=" * 50)
        print("Gamma:", gamma)
        print("Components:", components, flush=True)

        model = make_pipeline(
            RBFSampler(
                gamma=gamma,
                n_components=components,
                random_state=SEED
            ),
            SGDClassifier(
                loss="hinge",
                max_iter=50,
                class_weight="balanced",
                random_state=SEED
            )
        )

        start = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start

        predictions = model.predict(X_val)

        result = {
            "Seed": SEED,
            "Gamma": gamma,
            "Components": components,
            "Max Iterations": 50,
            "Accuracy": accuracy_score(
                y_val, predictions
            ),
            "Macro F1": f1_score(
                y_val, predictions,
                average="macro"
            ),
            "Weighted F1": f1_score(
                y_val, predictions,
                average="weighted"
            ),
            "Balanced Accuracy":
                balanced_accuracy_score(
                    y_val, predictions
                ),
            "Training Time": training_time
        }

        results.append(result)

        for key, value in result.items():
            print(key, ":", value)

        pd.DataFrame(results).to_csv(
            RESULTS_DIR / "SVM_Grid_Validation.csv",
            index=False
        )

        del model, predictions
        gc.collect()

df = pd.DataFrame(results)

df = df.sort_values(
    "Macro F1", ascending=False
)

print("\nFINAL SVM GRID RESULTS")
print(df.to_string(index=False))

print("\nBEST CONFIGURATION")
print(df.iloc[0].to_string())

print("\nSVM grid completed successfully.")