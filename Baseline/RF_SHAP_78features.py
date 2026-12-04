
print('---------------------------------------------------------------------------------')
print('Initializing RF program')
print('---------------------------------------------------------------------------------')
print('')
#---------------------------------------------------------------------
# Importing Libraries
print('---------------------------------------------------------------------------------')
print('Importing Libraries')
print('---------------------------------------------------------------------------------')
print('')

import time
import os
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import math
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from collections import Counter
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
from sklearn.metrics import auc
import shap
from scipy.special import softmax
np.random.seed(0)

#---------------------------------------------------------------------
# Defining metric equations

print('---------------------------------------------------------------------------------')
print('Defining Metric Equations')
print('---------------------------------------------------------------------------------')
print('')
def print_feature_importances_shap_values(shap_values, features):
    '''
    Prints the feature importances based on SHAP values in an ordered way
    shap_values -> The SHAP values calculated from a shap.Explainer object
    features -> The name of the features, on the order presented to the explainer
    '''
    # Calculates the feature importance (mean absolute shap value) for each feature
    importances = []
    for i in range(shap_values.values.shape[1]):
        importances.append(np.mean(np.abs(shap_values.values[:, i])))
    # Calculates the normalized version
    importances_norm = softmax(importances)
    # Organize the importances and columns in a dictionary
    feature_importances = {fea: imp for imp, fea in zip(importances, features)}
    feature_importances_norm = {fea: imp for imp, fea in zip(importances_norm, features)}
    # Sorts the dictionary
    feature_importances = {k: v for k, v in sorted(feature_importances.items(), key=lambda item: item[1], reverse = True)}
    feature_importances_norm= {k: v for k, v in sorted(feature_importances_norm.items(), key=lambda item: item[1], reverse = True)}
    # Prints the feature importances
    for k, v in feature_importances.items():
        print(f"{k} -> {v:.4f} (softmax = {feature_importances_norm[k]:.4f})")


def ACC(TP,TN,FP,FN):
    Acc = (TP+TN)/(TP+FP+FN+TN)
    return Acc
def ACC_2 (TP, FN):
    ac = (TP/(TP+FN))
    return ac
def PRECISION(TP,FP):
    Precision = TP/(TP+FP)
    return Precision
def RECALL(TP,FN):
    Recall = TP/(TP+FN)
    return Recall
def F1(Recall, Precision):
    F1 = 2 * Recall * Precision / (Recall + Precision)
    return F1
def BACC(TP,TN,FP,FN):
    BACC =(TP/(TP+FN)+ TN/(TN+FP))*0.5
    return BACC
def MCC(TP,TN,FP,FN):
    MCC = (TN*TP-FN*FP)/(((TP+FP)*(TP+FN)*(TN+FP)*(TN+FN))**.5)
    return MCC
def AUC_ROC(y_test_bin,y_score):
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    auc_avg = 0
    counting = 0
    for i in range(n_classes):
      fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
      auc_avg += auc(fpr[i], tpr[i])
      counting = i+1
    return auc_avg/counting
#---------------------------------------------------------------------
# Defining features of interest
print('---------------------------------------------------------------------------------')
print('Defining features of interest')
print('---------------------------------------------------------------------------------')
print('')
req_cols = [' Destination Port',' Flow Duration',' Total Fwd Packets',' Total Backward Packets','Total Length of Fwd Packets',' Total Length of Bwd Packets',' Fwd Packet Length Max',' Fwd Packet Length Min',' Fwd Packet Length Mean',' Fwd Packet Length Std','Bwd Packet Length Max',' Bwd Packet Length Min',' Bwd Packet Length Mean',' Bwd Packet Length Std','Flow Bytes/s',' Flow Packets/s',' Flow IAT Mean',' Flow IAT Std',' Flow IAT Max',' Flow IAT Min','Fwd IAT Total',' Fwd IAT Mean',' Fwd IAT Std',' Fwd IAT Max',' Fwd IAT Min','Bwd IAT Total',' Bwd IAT Mean',' Bwd IAT Std',' Bwd IAT Max',' Bwd IAT Min','Fwd PSH Flags',' Bwd PSH Flags',' Fwd URG Flags',' Bwd URG Flags',' Fwd Header Length',' Bwd Header Length','Fwd Packets/s',' Bwd Packets/s',' Min Packet Length',' Max Packet Length',' Packet Length Mean',' Packet Length Std',' Packet Length Variance','FIN Flag Count',' SYN Flag Count',' RST Flag Count',' PSH Flag Count',' ACK Flag Count',' URG Flag Count',' CWE Flag Count',' ECE Flag Count',' Down/Up Ratio',' Average Packet Size',' Avg Fwd Segment Size',' Avg Bwd Segment Size',' Fwd Header Length','Fwd Avg Bytes/Bulk',' Fwd Avg Packets/Bulk',' Fwd Avg Bulk Rate',' Bwd Avg Bytes/Bulk',' Bwd Avg Packets/Bulk','Bwd Avg Bulk Rate','Subflow Fwd Packets',' Subflow Fwd Bytes',' Subflow Bwd Packets',' Subflow Bwd Bytes','Init_Win_bytes_forward',' Init_Win_bytes_backward',' act_data_pkt_fwd',' min_seg_size_forward','Active Mean',' Active Std',' Active Max',' Active Min','Idle Mean',' Idle Std',' Idle Max',' Idle Min',' Label']
#---------------------------------------------------------------------
#Load Databases from csv file
print('---------------------------------------------------------------------------------')
print('Loading Databases')
print('---------------------------------------------------------------------------------')
print('')


df0 = pd.read_csv ('../CICIDS2017/Wednesday-workingHours.pcap_ISCX.csv')

df1 = pd.read_csv ('../CICIDS2017/Tuesday-WorkingHours.pcap_ISCX.csv')

df2 = pd.read_csv ('../CICIDS2017/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv')

df3 = pd.read_csv ('../CICIDS2017/Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv')

df4 = pd.read_csv ('../CICIDS2017/Monday-WorkingHours.pcap_ISCX.csv')

df5 = pd.read_csv ('../CICIDS2017/Friday-WorkingHours-Morning.pcap_ISCX.csv')

df6 = pd.read_csv ('../CICIDS2017/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv')

df7 = pd.read_csv ('../CICIDS2017/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv')


frames = [df0, df1, df2, df3, df4, df5, df6, df7]

df = pd.concat(frames, ignore_index=True)

del frames, df0, df1, df2, df3, df4, df5, df6, df7

import gc
gc.collect()

df = df.sample(frac=1)
#---------------------------------------------------------------------
# Normalize database
print('---------------------------------------------------------------------------------')
print('Normalizing database')
print('---------------------------------------------------------------------------------')
print('')


df_max_scaled = df.copy()
# y = df_max_scaled[' Label'].replace({'DoS GoldenEye': 'Dos/Ddos', 'DoS Hulk': 'Dos/Ddos', 'DoS Slowhttptest': 'Dos/Ddos', 'DoS slowloris': 'Dos/Ddos', 'Heartbleed': 'Dos/Ddos', 'DDoS': 'Dos/Ddos','FTP-Patator': 'Brute Force', 'SSH-Patator': 'Brute Force','Web Attack - Brute Force': 'Web Attack', 'Web Attack - Sql Injection': 'Web Attack', 'Web Attack - XSS': 'Web Attack'})

y = df_max_scaled[' Label'].replace({'DoS GoldenEye': 'Dos/Ddos',
                                    'DoS Hulk': 'Dos/Ddos',
                                    'DoS Slowhttptest': 'Dos/Ddos',
                                    'DoS slowloris': 'Dos/Ddos',
                                    'Heartbleed': 'Dos/Ddos',
                                    'DDoS': 'Dos/Ddos',
                                    'FTP-Patator': 'Brute Force',
                                    'SSH-Patator': 'Brute Force',
                                    'Web Attack - Brute Force': 'Web Attack',
                                    'Web Attack - Sql Injection': 'Web Attack',
                                    'Web Attack - XSS': 'Web Attack',
                                    'Web Attack   XSS': 'Web Attack',
                                    'Web Attack   Sql Injection': 'Web Attack',
                                    'Web Attack   Brute Force': 'Web Attack'
                                   })

# Normalize all web-attack variants, including the replacement character in raw CSV labels.
y = y.map(lambda value: 'Web Attack' if str(value).strip().startswith('Web Attack') else value)
print('Classes after grouping:', sorted(y.unique()))
assert y.nunique() == 7, f'Expected 7 classes, found {y.nunique()}: {sorted(y.unique())}'

df_max_scaled.pop(' Label')
df_max_scaled
for col in df_max_scaled.columns:
    t = abs(df_max_scaled[col].max())
    df_max_scaled[col] = df_max_scaled[col]/t
df_max_scaled
df = df_max_scaled.assign( Label = y)
#df
df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

#---------------------------------------------------------------------
# Separate features and labels

print('---------------------------------------------------------------------------------')
print('Counting labels')
print('---------------------------------------------------------------------------------')
print('')

y = df.pop('Label')
X = df
# summarize class distribution
counter = Counter(y)
print(counter)
df = X.assign( Label = y)
df = df.drop_duplicates()
y = df.pop('Label')
X = df
# summarize class distribution
counter = Counter(y)
print('after removing duplicates:',counter)
df = X.assign( Label = y)

print('---------------------------------------------------------------------------------')
# Separate Training and Testing db
print('---------------------------------------------------------------------------------')
print('Separating Training and Testing db')
print('---------------------------------------------------------------------------------')
print('')

df['is_train'] = np.random.uniform(0, 1, len(df)) <= .70

train, test = df[df['is_train']==True], df[df['is_train']==False]
features = df.columns.drop(['Label', 'is_train'])
assert len(features) == 78, f'Expected 78 features, found {len(features)}'
assert all(pd.api.types.is_numeric_dtype(df[col]) for col in features), 'Non-numeric feature found'
print('Feature count:', len(features))
print('Train rows:', len(train), 'Test rows:', len(test))

y_train, label = pd.factorize(train['Label'])
y_test = label.get_indexer(test['Label'])
assert (y_test >= 0).all(), 'Unknown labels found in test set'

# Separate features and labels
print('---------------------------------------------------------------------------------')
print('Separating features and labels')
print('---------------------------------------------------------------------------------')
print('')

y = df.pop('Label')
X = df
# summarize class distribution
counter = Counter(y)
print('---------------------------------------------------------------------------------')
print('---------------------------------------------------------------------------------')

#Converting each species
y = y_train
print('---------------------------------------------------------------------------------')
print('Defining the RF model')
print('---------------------------------------------------------------------------------')
print('')

clf = RandomForestClassifier(max_depth = 10,  n_estimators = 100, min_samples_split = 2, n_jobs = -1)
#------------------------------------------------------------------------------
print('------------------------------------------------------------------------------')
print('---------------------------------------------------------------------------------')
print('Training the model')
print('---------------------------------------------------------------------------------')
print('')#START TIMER MODEL
start = time.time()
model = clf.fit(train[features], y)
#END TIMER MODEL
end = time.time()
print('ELAPSE TIME MODEL: ',(end - start)/60, 'min')
print('------------------------------------------------------------------------------')
#------------------------------------------------------------------------------
#START TIMER PREDICTION
start = time.time()
preds = clf.predict(test[features])
#END TIMER PREDICTION
end = time.time()
print('ELAPSE TIME PREDICTION: ',(end - start)/60, 'min')
#---------------------------------------------------------------------
y_pred = clf.predict_proba(test[features])
pred_label = label[preds]
from sklearn.metrics import f1_score, classification_report

# RF All Features - Macro F1
true_labels = test["Label"]

macro_f1 = f1_score(
    true_labels,
    pred_label,
    average="macro",
    zero_division=0
)

print("RF All Features - Macro F1:", round(macro_f1 * 100, 2), "%")
print(classification_report(true_labels, pred_label, zero_division=0))
print('---------------------------------------------------------------------------------')
print('Generating Confusion Matrix')
print('---------------------------------------------------------------------------------')
print('')

from sklearn.metrics import confusion_matrix as sklearn_confusion_matrix
class_names = list(label)
confusion_matrix = pd.DataFrame(
    sklearn_confusion_matrix(test['Label'], pred_label, labels=class_names),
    index=class_names, columns=class_names
)
print(confusion_matrix)

#---------------------------------------------------------------------
FP = confusion_matrix.sum(axis=0) - np.diag(confusion_matrix)
FN = confusion_matrix.sum(axis=1) - np.diag(confusion_matrix)
TP = np.diag(confusion_matrix)
TN = confusion_matrix.values.sum() - (FP + FN + TP)
TP_total = sum(TP)
TN_total = sum(TN)
FP_total = sum(FP)
FN_total = sum(FN)

#---------------------------------------------------------------------
TP_total = np.array(TP_total,dtype=np.float64)
TN_total = np.array(TN_total,dtype=np.float64)
FP_total = np.array(FP_total,dtype=np.float64)
FN_total = np.array(FN_total,dtype=np.float64)
Acc = ACC(TP_total,TN_total, FP_total, FN_total)
Precision = PRECISION(TP_total, FP_total)
Recall = RECALL(TP_total, FN_total)
F1 = F1(Recall,Precision)
BACC = BACC(TP_total,TN_total, FP_total, FN_total)
MCC = MCC(TP_total,TN_total, FP_total, FN_total)
print('---------------------------------------------------------------------------------')
print('Accuracy total: ', Acc)
print('Precision total: ', Precision )
print('Recall total: ', Recall )
print('F1 total: ', F1 )
print('BACC total: ', BACC)
print('MCC total: ', MCC)
#---------------------------------------------------------------------
y_test_bin = label_binarize(y_test,classes = [0,1,2,3,4,5,6])
n_classes = y_test_bin.shape[1]

if len(np.unique(y_test)) == len(label):
    print('AUC_ROC total: ', roc_auc_score(y_test, y_pred, multi_class='ovr', labels=np.arange(len(label))))
else:
    print('AUC_ROC total: not calculated (some classes absent from test set)')
for i in range(0,len(TP)):
    Acc = ACC(TP[i],TN[i], FP[i], FN[i])
    print('Accuracy: ', label[i] ,' - ' , Acc)
print('---------------------------------------------------------------------------------')


print('RF evaluation completed. SHAP analysis is reserved for a separate run.')

# SHAP analysis for all 78 features
import shap
import matplotlib.pyplot as plt

print("\nStarting SHAP analysis...")

# Select samples from the training dataset
X_shap = train[features].sample(
    n=200, random_state=42
)

# Calculate SHAP values
explainer = shap.TreeExplainer(clf)
shap_values = explainer(X_shap)

# Mean absolute SHAP values across samples
class_importance = np.abs(
    shap_values.values
).mean(axis=0)

# Overall importance across all classes
overall_importance = class_importance.mean(axis=1)

ranking = pd.DataFrame({
    "Feature": features,
    "SHAP Importance": overall_importance
}).sort_values(
    "SHAP Importance", ascending=False
)

print("\n===== OVERALL TOP 15 FEATURES =====")
print(ranking.head(15).to_string(index=False))

ranking.to_csv(
    "RF78_SHAP_Feature_Ranking.csv", index=False
)

# Top 5 features for each class
class_results = {}

for i, class_name in enumerate(label):

    importance = pd.Series(
        class_importance[:, i],
        index=features
    ).sort_values(ascending=False)

    class_results[str(class_name)] = (
        importance.head(5).index.tolist()
    )

    print(f"\n===== {class_name}: TOP 5 =====")
    print(importance.head(5))

class_table = pd.DataFrame(
    class_results,
    index=range(1, 6)
)

class_table.to_csv(
    "RF78_SHAP_Class_Top5.csv",
    index_label="Rank"
)

# Overall SHAP importance graph
ranking.head(15).sort_values(
    "SHAP Importance"
).plot.barh(
    x="Feature",
    y="SHAP Importance",
    legend=False,
    figsize=(10, 7)
)

plt.title("Random Forest - Top 15 SHAP Features")
plt.xlabel("Mean Absolute SHAP Value")
plt.tight_layout()
plt.savefig("RF78_SHAP_Top15.png", dpi=200)
plt.close()

print("\nSHAP analysis completed.")

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report
)
import time

print("\n===== RF SHAP TOP 15 EXPERIMENT =====")

# Select the top 15 features using SHAP
top15 = ranking.head(15)["Feature"].tolist()

print("\nSelected features:")
for i, feature in enumerate(top15, 1):
    print(i, feature)

# Use the same Random Forest parameters
rf_top15 = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=2,
    n_jobs=-1
)

# Train using the same training dataset
start = time.time()

rf_top15.fit(train[top15], y_train)

training_time = time.time() - start

# Evaluate on the same testing dataset
pred_top15 = rf_top15.predict(test[top15])

print("\n===== FINAL RESULTS =====")

print("Accuracy:",
      accuracy_score(y_test, pred_top15))

print("Macro F1:",
      f1_score(y_test, pred_top15,
               average="macro"))

print("Balanced Accuracy:",
      balanced_accuracy_score(y_test, pred_top15))

print("Training Time:", training_time, "seconds")

print("\nClassification Report:")

print(classification_report(
    y_test,
    pred_top15,
    labels=list(range(len(label))),
    target_names=list(label),
    zero_division=0
))
