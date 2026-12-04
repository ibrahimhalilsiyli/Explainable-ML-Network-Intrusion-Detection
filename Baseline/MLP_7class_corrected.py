"""Corrected evaluation of the paper's all-feature CICIDS2017 MLP.
Changes: 7-class label normalization, consistent label encoding, standard metrics.
Preserved: original full-data max scaling BEFORE split, random 70/30 mask,
MLPClassifier(random_state=1,max_iter=300). No deduplication or SHAP.
NOTE: Original global scaling is retained for comparability and can leak test statistics.
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, classification_report, confusion_matrix

DATA_DIR = Path(r"../CICIDS2017")
np.random.seed(0)
REQ_COLS = [' Destination Port', ' Flow Duration', ' Total Fwd Packets', ' Total Backward Packets', 'Total Length of Fwd Packets', ' Total Length of Bwd Packets', ' Fwd Packet Length Max', ' Fwd Packet Length Min', ' Fwd Packet Length Mean', ' Fwd Packet Length Std', 'Bwd Packet Length Max', ' Bwd Packet Length Min', ' Bwd Packet Length Mean', ' Bwd Packet Length Std', 'Flow Bytes/s', ' Flow Packets/s', ' Flow IAT Mean', ' Flow IAT Std', ' Flow IAT Max', ' Flow IAT Min', 'Fwd IAT Total', ' Fwd IAT Mean', ' Fwd IAT Std', ' Fwd IAT Max', ' Fwd IAT Min', 'Bwd IAT Total', ' Bwd IAT Mean', ' Bwd IAT Std', ' Bwd IAT Max', ' Bwd IAT Min', 'Fwd PSH Flags', ' Bwd PSH Flags', ' Fwd URG Flags', ' Bwd URG Flags', ' Fwd Header Length', ' Bwd Header Length', 'Fwd Packets/s', ' Bwd Packets/s', ' Min Packet Length', ' Max Packet Length', ' Packet Length Mean', ' Packet Length Std', ' Packet Length Variance', 'FIN Flag Count', ' SYN Flag Count', ' RST Flag Count', ' PSH Flag Count', ' ACK Flag Count', ' URG Flag Count', ' CWE Flag Count', ' ECE Flag Count', ' Down/Up Ratio', ' Average Packet Size', ' Avg Fwd Segment Size', ' Avg Bwd Segment Size', ' Fwd Header Length', 'Fwd Avg Bytes/Bulk', ' Fwd Avg Packets/Bulk', ' Fwd Avg Bulk Rate', ' Bwd Avg Bytes/Bulk', ' Bwd Avg Packets/Bulk', 'Bwd Avg Bulk Rate', 'Subflow Fwd Packets', ' Subflow Fwd Bytes', ' Subflow Bwd Packets', ' Subflow Bwd Bytes', 'Init_Win_bytes_forward', ' Init_Win_bytes_backward', ' act_data_pkt_fwd', ' min_seg_size_forward', 'Active Mean', ' Active Std', ' Active Max', ' Active Min', 'Idle Mean', ' Idle Std', ' Idle Max', ' Idle Min', ' Label']
FILES = ['Wednesday-workingHours.pcap_ISCX.csv', 'Tuesday-WorkingHours.pcap_ISCX.csv', 'Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv', 'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv', 'Monday-WorkingHours.pcap_ISCX.csv', 'Friday-WorkingHours-Morning.pcap_ISCX.csv', 'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv', 'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv']

def normalize_label(value):
    s = str(value).strip()
    if s in ('DDoS','DoS GoldenEye','DoS Hulk','DoS Slowhttptest','DoS slowloris','Heartbleed'):
        return 'Dos/Ddos'
    if s in ('FTP-Patator','SSH-Patator'):
        return 'Brute Force'
    if s.startswith('Web Attack'):
        return 'Web Attack'
    return s

def main():
    frames = []
    for filename in FILES:
        path = DATA_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f"CSV missing: {path}")
        print(f"Loading: {filename}", flush=True)
        frames.append(pd.read_csv(path, usecols=REQ_COLS))
    df = pd.concat(frames, ignore_index=True)
    del frames
    print('Raw rows:', len(df), flush=True)
    df = df.sample(frac=1)  # original seeded shuffle
    y = df[' Label'].map(normalize_label)
    X = df.drop(columns=[' Label'])
    print('Numeric features:', X.shape[1], flush=True)
    # Preserve the ORIGINAL GitHub global max scaling to isolate label/evaluation fixes.
    for col in X.columns:
        maximum = abs(X[col].max())
        if maximum != 0 and np.isfinite(maximum):
            X[col] = X[col] / maximum
        else:
            X[col] = 0.0
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    is_train = np.random.uniform(0, 1, len(X)) <= 0.70
    train_labels = y.loc[is_train]
    test_labels = y.loc[~is_train]
    classes = pd.Index(pd.unique(train_labels))
    train_codes = classes.get_indexer(train_labels)
    test_codes = classes.get_indexer(test_labels)
    if (test_codes < 0).any():
        raise ValueError('Test contains a class absent from training; cannot evaluate safely.')
    print('Classes:', list(classes), flush=True)
    print('Train:', int(is_train.sum()), 'Test:', int((~is_train).sum()), flush=True)
    print('Train class counts:', train_labels.value_counts().to_dict(), flush=True)
    model = MLPClassifier(random_state=1, max_iter=300)
    print('Training MLP...', flush=True)
    start = time.time()
    model.fit(X.loc[is_train], train_codes)
    print(f'Training minutes: {(time.time()-start)/60:.2f}', flush=True)
    predicted_codes = model.predict(X.loc[~is_train])
    print('\nSTANDARD METRICS')
    print('Accuracy:', accuracy_score(test_codes, predicted_codes))
    print('Macro F1:', f1_score(test_codes, predicted_codes, average='macro', zero_division=0))
    print('Balanced accuracy:', balanced_accuracy_score(test_codes, predicted_codes))
    print('\nClassification report:')
    print(classification_report(test_codes, predicted_codes, labels=range(len(classes)), target_names=list(classes), zero_division=0))
    print('Confusion matrix (rows=actual, columns=predicted):')
    print(pd.DataFrame(confusion_matrix(test_codes, predicted_codes, labels=range(len(classes))), index=classes, columns=classes).to_string())
    print('\nCompleted. SHAP/ROC-AUC intentionally skipped.')

if __name__ == '__main__':
    main()
