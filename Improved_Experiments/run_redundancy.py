
import numpy as np
import pandas as pd

from pipeline import load_dataset, RESULTS_DIR

X, y = load_dataset()

print("\nFeature Redundancy Analysis")

pairs = [
    (
        "Bwd Packet Length Mean",
        "Avg Bwd Segment Size"
    ),
    (
        "Fwd Packet Length Mean",
        "Avg Fwd Segment Size"
    ),
    (
        "Total Length of Fwd Packets",
        "Subflow Fwd Bytes"
    ),
    (
        "Total Length of Bwd Packets",
        "Subflow Bwd Bytes"
    ),
    (
        "Total Fwd Packets",
        "Subflow Fwd Packets"
    ),
    (
        "Total Backward Packets",
        "Subflow Bwd Packets"
    )
]

results = []

for first, second in pairs:

    if first not in X.columns or second not in X.columns:
        print("\nMissing feature:", first, second)
        continue

    a = X[first].to_numpy(dtype=np.float64)
    b = X[second].to_numpy(dtype=np.float64)

    correlation = np.corrcoef(a, b)[0, 1]

    exact_match = np.mean(a == b) * 100

    approximate_match = np.mean(
        np.isclose(a, b, rtol=1e-5, atol=1e-6)
    ) * 100

    mean_difference = np.mean(np.abs(a - b))

    results.append({
        "Feature 1": first,
        "Feature 2": second,
        "Correlation": correlation,
        "Exact Match (%)": exact_match,
        "Approximate Match (%)": approximate_match,
        "Mean Absolute Difference": mean_difference
    })

    print("\n", first, "vs", second)
    print("Correlation:", correlation)
    print("Exact Match (%):", exact_match)
    print("Approximate Match (%):", approximate_match)
    print("Mean Absolute Difference:", mean_difference)

# Check variance and standard deviation

if (
    "Packet Length Std" in X.columns
    and "Packet Length Variance" in X.columns
):

    a = X["Packet Length Std"].to_numpy(
        dtype=np.float64
    ) ** 2

    b = X["Packet Length Variance"].to_numpy(
        dtype=np.float64
    )

    results.append({
        "Feature 1": "Packet Length Std squared",
        "Feature 2": "Packet Length Variance",
        "Correlation": np.corrcoef(a, b)[0, 1],
        "Exact Match (%)": np.mean(a == b) * 100,
        "Approximate Match (%)": np.mean(
            np.isclose(a, b, rtol=1e-5, atol=1e-6)
        ) * 100,
        "Mean Absolute Difference": np.mean(
            np.abs(a - b)
        )
    })

summary = pd.DataFrame(results)

summary.to_csv(
    RESULTS_DIR / "Feature_Redundancy_Analysis.csv",
    index=False
)

print("\nFINAL REDUNDANCY RESULTS")
print(summary.to_string(index=False))

print("\nFeature redundancy analysis completed.")
