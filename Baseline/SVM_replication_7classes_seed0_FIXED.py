# SVM CICIDS2017 — corrected replication, 7 classes
# Original method: 8 CSVs, drop duplicates before max-abs scaling,
# 70/30 seeded random split, RBFSampler(gamma=1, random_state=1),
# SGDClassifier(max_iter=20, loss="hinge", random_state=0).
# Fixes: consistent label encoding; test RBF transform (not refit);
# Web Attack mojibake label consolidation; finite values; standard metrics.
# This is a corrected replication, not an unchanged run of GitHub code.

from pathlib import Path
import time
import gc
import numpy as np
import pandas as pd
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, balanced_accuracy_score,
                             classification_report, confusion_matrix)

DATA_DIR = Path(r"../CICIDS2017")
np.random.seed(0)

REQ_COLS = [' Destination Port', ' Flow Duration', ' Total Fwd Packets', ' Total Backward Packets', 'Total Length of Fwd Packets', ' Total Length of Bwd Packets', ' Fwd Packet Length Max', ' Fwd Packet Length Min', ' Fwd Packet Length Mean', ' Fwd Packet Length Std', 'Bwd Packet Length Max', ' Bwd Packet Length Min', ' Bwd Packet Length Mean', ' Bwd Packet Length Std', 'Flow Bytes/s', ' Flow Packets/s', ' Flow IAT Mean', ' Flow IAT Std', ' Flow IAT Max', ' Flow IAT Min', 'Fwd IAT Total', ' Fwd IAT Mean', ' Fwd IAT Std', ' Fwd IAT Max', ' Fwd IAT Min', 'Bwd IAT Total', ' Bwd IAT Mean', ' Bwd IAT Std', ' Bwd IAT Max', ' Bwd IAT Min', 'Fwd PSH Flags', ' Bwd PSH Flags', ' Fwd URG Flags', ' Bwd URG Flags', ' Fwd Header Length', ' Bwd Header Length', 'Fwd Packets/s', ' Bwd Packets/s', ' Min Packet Length', ' Max Packet Length', ' Packet Length Mean', ' Packet Length Std', ' Packet Length Variance', 'FIN Flag Count', ' SYN Flag Count', ' RST Flag Count', ' PSH Flag Count', ' ACK Flag Count', ' URG Flag Count', ' CWE Flag Count', ' ECE Flag Count', ' Down/Up Ratio', ' Average Packet Size', ' Avg Fwd Segment Size', ' Avg Bwd Segment Size', 'Fwd Avg Bytes/Bulk', ' Fwd Avg Packets/Bulk', ' Fwd Avg Bulk Rate', ' Bwd Avg Bytes/Bulk', ' Bwd Avg Packets/Bulk', 'Bwd Avg Bulk Rate', 'Subflow Fwd Packets', ' Subflow Fwd Bytes', ' Subflow Bwd Packets', ' Subflow Bwd Bytes', 'Init_Win_bytes_forward', ' Init_Win_bytes_backward', ' act_data_pkt_fwd', ' min_seg_size_forward', 'Active Mean', ' Active Std', ' Active Max', ' Active Min', 'Idle Mean', ' Idle Std', ' Idle Max', ' Idle Min', ' Label']
CSV_FILES = ['Wednesday-workingHours.pcap_ISCX.csv', 'Tuesday-WorkingHours.pcap_ISCX.csv', 'Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv', 'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv', 'Monday-WorkingHours.pcap_ISCX.csv', 'Friday-WorkingHours-Morning.pcap_ISCX.csv', 'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv', 'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv']

print("SVM — corrected 7-class replication (fixed seed 0)")
frames = []
for filename in CSV_FILES:
    path = DATA_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")
    print("Loading:", filename, flush=True)
    frames.append(pd.read_csv(path, usecols=REQ_COLS, low_memory=False))

df = pd.concat(frames, ignore_index=True)
del frames
gc.collect()
print("Raw rows:", len(df))
# Match original GitHub sequence: shuffle -> deduplicate -> scale -> split.
df = df.sample(frac=1)
df = df.drop_duplicates()
print("After deduplication:", len(df))

labels = df.pop(" Label").astype(str).str.strip()
labels = labels.replace({
    "DoS GoldenEye": "Dos/Ddos", "DoS Hulk": "Dos/Ddos",
    "DoS Slowhttptest": "Dos/Ddos", "DoS slowloris": "Dos/Ddos",
    "Heartbleed": "Dos/Ddos", "DDoS": "Dos/Ddos",
    "FTP-Patator": "Brute Force", "SSH-Patator": "Brute Force",
})
# Includes malformed Web Attack text containing the replacement character.
labels = labels.str.replace(r"^Web Attack.*", "Web Attack", regex=True)
print("Label counts:\n", labels.value_counts().to_string())
expected = {"BENIGN", "Bot", "Brute Force", "Dos/Ddos", "Infiltration", "PortScan", "Web Attack"}
if set(labels.unique()) != expected:
    raise ValueError(f"Unexpected labels: {sorted(set(labels.unique()) - expected)}")

# Match original maximum-absolute-value scaling (performed before splitting).
# Zero/inf/NaN cleanup is a compatibility correction.
for col in df.columns:
    numeric = pd.to_numeric(df[col], errors="coerce")
    t = abs(numeric.max())
    if not np.isfinite(t) or t == 0:
        t = 1.0
    df[col] = (numeric / t).replace([np.inf, -np.inf], np.nan).fillna(0)

# Keep original random 70/30 split after initial shuffle.
mask = np.random.uniform(0, 1, len(df)) <= 0.70
features = list(df.columns)
print("Feature count:", len(features))
print("Features:", features)
print("Train rows:", int(mask.sum()), "Test rows:", int((~mask).sum()))

# Fit mapping once so numeric class IDs agree across train and test.
y_train, class_names = pd.factorize(labels[mask])
y_test = class_names.get_indexer(labels[~mask])
if (y_test < 0).any():
    raise ValueError("Test set contains a class absent from training")

X_train = df.loc[mask, features]
X_test = df.loc[~mask, features]
del df, labels, mask
gc.collect()

print("Training SVM...", flush=True)
t0 = time.perf_counter()
rbf_feature = RBFSampler(gamma=1, random_state=1)
X_features = rbf_feature.fit_transform(X_train)
clf = SGDClassifier(max_iter=20, loss="hinge", random_state=0)
clf.fit(X_features, y_train)  # REQUIRED: train before predict
print("Fitted classes:", [str(class_names[i]) for i in clf.classes_], flush=True)
del X_features, X_train
gc.collect()
print("Training time (minutes):", round((time.perf_counter() - t0) / 60, 3))

print("Predicting...", flush=True)
t1 = time.perf_counter()
X_test_rbf = rbf_feature.transform(X_test)  # transform, never fit_transform
pred = clf.predict(X_test_rbf)
del X_test_rbf, X_test
gc.collect()
print("Prediction time (minutes):", round((time.perf_counter() - t1) / 60, 3))

print("\n--- STANDARD METRICS ---")
print("Accuracy:", accuracy_score(y_test, pred))
print("Precision macro:", precision_score(y_test, pred, average="macro", zero_division=0))
print("Recall macro:", recall_score(y_test, pred, average="macro", zero_division=0))
print("F1 macro:", f1_score(y_test, pred, average="macro", zero_division=0))
print("Balanced accuracy:", balanced_accuracy_score(y_test, pred))
print("\nClassification report:")
print(classification_report(y_test, pred, labels=np.arange(len(class_names)),
                            target_names=list(class_names), zero_division=0))
print("\nConfusion matrix (rows=true, columns=predicted):")
print(pd.DataFrame(confusion_matrix(y_test, pred, labels=np.arange(len(class_names))),
                   index=class_names, columns=class_names).to_string())
print("\nFinished successfully.")
# SHAP and ROC-AUC are intentionally separate experiments; no misleading
# calibration of the raw features without the RBF transform.
