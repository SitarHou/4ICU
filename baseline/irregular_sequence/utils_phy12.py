
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import random
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import time
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score
import h5py
import os
import json
import yaml

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def get_tasks_for_dataset(dataset):
    cfg = load_yaml(r"D:\MoE\project1\configs\datasets.yaml")
    return cfg[dataset]   # dict: {task: weight}

def get_data_split(dataset='mimic', predictive_label='mort_icu', imputation =None):

    if dataset == 'mimic':
        with h5py.File("D:/4ICU/extraction/METRE/code/PDict/mimic_PDict_train.h5", "r") as f:
            Pdict_train = {
                "arr": f["value"][:],
                "time": f["time"][:],
                "length": f["length"][:],
                "id": f["id"][:],
                "mask": f["mask"][:].astype(np.float32)
            }
        with h5py.File("D:/4ICU/extraction/METRE/code/PDict/mimic_PDict_val.h5", "r") as f:
            Pdict_val = {
                "arr": f["value"][:],
                "time": f["time"][:],
                "length": f["length"][:],
                "id": f["id"][:],
                "mask": f["mask"][:].astype(np.float32)
            }
        split = np.load("D:/4ICU/extraction/METRE/code/PDict/mimic_icu_death.npy", allow_pickle=True).item()
        label_df = pd.read_csv("D:/4ICU/extraction/METRE/code/PDict/mimic_labels.csv")
        stats = np.load("D:/4ICU/extraction/METRE/code/PDict/mimic_hdf_stats.npz")
        mf = stats["mf"]

        if predictive_label !='phenotype':
            train_valid = set(label_df.loc[label_df[predictive_label].notna(), 'stay_id'].astype(str))
            train_label = label_df.set_index(label_df['stay_id'].astype(str))[predictive_label].to_dict()
        else:
            train_valid =set(label_df.loc[label_df.iloc[:, -25:].notna().all(axis=1), 'stay_id'].astype(str))
            train_label = label_df.set_index(label_df['stay_id'].astype(str)).iloc[:, -25:].to_dict('index')

        train_ids = set(map(str, split['train_idx']))
        train_ids = train_ids & train_valid
        ids = Pdict_train["id"].astype(str)
        mask = np.isin(ids, list(train_ids))
        Ptrain = {
            "arr": Pdict_train["arr"][mask],
            "time": Pdict_train["time"][mask],
            "length": Pdict_train["length"][mask],
            "id": Pdict_train["id"][mask],
            "mask": Pdict_train["mask"][mask]
        }

        if predictive_label !='phenotype':
            ytrain = np.array([train_label[str(i)] for i in Ptrain["id"]])
        else:
            ytrain = np.array([list(train_label[str(i)].values()) for i in Ptrain["id"]])


        if predictive_label != 'phenotype':
            val_valid = set(label_df.loc[label_df[predictive_label].notna(), 'stay_id'].astype(str))
            val_label = label_df.set_index(label_df['stay_id'].astype(str))[predictive_label].to_dict()
        else:
            val_valid = set(label_df.loc[label_df.iloc[:, -25:].notna().all(axis=1), 'stay_id'].astype(str))
            val_label = label_df.set_index(label_df['stay_id'].astype(str)).iloc[:, -25:].to_dict('index')

        val_ids = set(map(str, split['val_idx']))
        val_ids = val_ids & val_valid
        ids = Pdict_val["id"].astype(str)
        mask = np.isin(ids, list(val_ids))
        Pval = {
            "arr": Pdict_val["arr"][mask],
            "time": Pdict_val["time"][mask],
            "length": Pdict_val["length"][mask],
            "id": Pdict_val["id"][mask],
            "mask": Pdict_val["mask"][mask]
        }

        if predictive_label != 'phenotype':
            yval = np.array([val_label[str(i)] for i in Pval["id"]])
        else:
            yval = np.array([list(val_label[str(i)].values()) for i in Pval["id"]])


    elif dataset == 'eicu':
        with h5py.File("D:/4ICU/extraction/METRE/code/PDict/eicu_PDict_train.h5", "r") as f:
            Pdict_train = {
                "arr": f["value"][:],
                "time": f["time"][:],
                "length": f["length"][:],
                "id": f["id"][:],
                "mask": f["mask"][:].astype(np.float32)
            }
        with h5py.File("D:/4ICU/extraction/METRE/code/PDict/eicu_PDict_val.h5", "r") as f:
            Pdict_val = {
                "arr": f["mask"][:],
                "time": f["time"][:],
                "length": f["length"][:],
                "id": f["id"][:],
                "mask": f["mask"][:].astype(np.float32)
            }

        split = np.load("D:/4ICU/extraction/METRE/code/PDict/eicu_icu_death.npy", allow_pickle=True).item()
        label_df = pd.read_csv("D:/4ICU/extraction/METRE/code/PDict/eicu_labels.csv")
        stats = np.load("D:/4ICU/extraction/METRE/code/PDict/eicu_hdf_stats.npz")
        mf = stats["mf"]

        if predictive_label != 'phenotype':
            train_valid = set(label_df.loc[label_df[predictive_label].notna(), 'patientunitstayid'].astype(str))
            train_label = label_df.set_index(label_df['patientunitstayid'].astype(str))[predictive_label].to_dict()
        else:
            train_valid = set(label_df.loc[label_df.iloc[:, -25:].notna().all(axis=1), 'patientunitstayid'].astype(str))
            train_label = label_df.set_index(label_df['patientunitstayid'].astype(str)).iloc[:, -25:].to_dict('index')

        train_ids = set(map(str, split['train_idx']))
        train_ids = train_ids & train_valid
        ids = Pdict_train["id"].astype(str)
        mask = np.isin(ids, list(train_ids))
        Ptrain = {
            "arr": Pdict_train["arr"][mask],
            "time": Pdict_train["time"][mask],
            "length": Pdict_train["length"][mask],
            "id": Pdict_train["id"][mask],
            "mask": Pdict_train["mask"][mask]
        }

        if predictive_label != 'phenotype':
            ytrain = np.array([train_label[str(i)] for i in Ptrain["id"]])
        else:
            ytrain = np.array([list(train_label[str(i)].values()) for i in Ptrain["id"]])

        if predictive_label != 'phenotype':
            val_valid = set(label_df.loc[label_df[predictive_label].notna(), 'patientunitstayid'].astype(str))
            val_label = label_df.set_index(label_df['patientunitstayid'].astype(str))[predictive_label].to_dict()
        else:
            val_valid = set(label_df.loc[label_df.iloc[:, -25:].notna().all(axis=1), 'patientunitstayid'].astype(str))
            val_label = label_df.set_index(label_df['patientunitstayid'].astype(str)).iloc[:, -25:].to_dict('index')

        val_ids = set(map(str, split['val_idx']))
        val_ids = val_ids & val_valid
        ids = Pdict_val["id"].astype(str)
        mask = np.isin(ids, list(val_ids))
        Pval = {
            "arr": Pdict_val["arr"][mask],
            "time": Pdict_val["time"][mask],
            "length": Pdict_val["length"][mask],
            "id": Pdict_val["id"][mask],
            "mask": Pdict_val["mask"][mask]
        }

        if predictive_label != 'phenotype':
            yval = np.array([val_label[str(i)] for i in Pval["id"]])
        else:
            yval = np.array([list(val_label[str(i)].values()) for i in Pval["id"]])

    elif dataset == 'sicdb':
        with h5py.File("D:/4ICU/extraction/METRE/code/PDict/sicdb_PDict_train.h5", "r") as f:
            Pdict_train = {
                "arr": f["value"][:],
                "time": f["time"][:],
                "length": f["length"][:],
                "id": f["id"][:],
                "mask": f["mask"][:].astype(np.float32)
            }
        with h5py.File("D:/4ICU/extraction/METRE/code/PDict/sicdb_PDict_val.h5", "r") as f:
            Pdict_val = {
                "arr": f["mask"][:],
                "time": f["time"][:],
                "length": f["length"][:],
                "id": f["id"][:],
                "mask": f["mask"][:].astype(np.float32)
            }
        split = np.load("D:/4ICU/extraction/METRE/code/PDict/sicdb_icu_death.npy", allow_pickle=True).item()
        label_df = pd.read_csv("D:/4ICU/extraction/METRE/code/PDict/sicdb_labels.csv")
        stats = np.load("D:/4ICU/extraction/METRE/code/PDict/sicdb_hdf_stats.npz")
        mf = stats["mf"]

        if predictive_label != 'phenotype':
            train_valid = set(label_df.loc[label_df[predictive_label].notna(), 'CaseID'].astype(str))
            train_label = label_df.set_index(label_df['CaseID'].astype(str))[predictive_label].to_dict()
        else:
            train_valid = set(label_df.loc[label_df.iloc[:, -25:].notna().all(axis=1), 'CaseID'].astype(str))
            train_label = label_df.set_index(label_df['CaseID'].astype(str)).iloc[:, -25:].to_dict('index')

        train_ids = set(map(str, split['train_idx']))
        train_ids = train_ids & train_valid
        ids = Pdict_train["id"].astype(str)
        mask = np.isin(ids, list(train_ids))
        Ptrain = {
            "arr": Pdict_train["arr"][mask],
            "time": Pdict_train["time"][mask],
            "length": Pdict_train["length"][mask],
            "id": Pdict_train["id"][mask],
            "mask": Pdict_train["mask"][mask]
        }

        if predictive_label != 'phenotype':
            ytrain = np.array([train_label[str(i)] for i in Ptrain["id"]])
        else:
            ytrain = np.array([list(train_label[str(i)].values()) for i in Ptrain["id"]])

        if predictive_label != 'phenotype':
            val_valid = set(label_df.loc[label_df[predictive_label].notna(), 'CaseID'].astype(str))
            val_label = label_df.set_index(label_df['CaseID'].astype(str))[predictive_label].to_dict()
        else:
            val_valid = set(label_df.loc[label_df.iloc[:, -25:].notna().all(axis=1), 'CaseID'].astype(str))
            val_label = label_df.set_index(label_df['CaseID'].astype(str)).iloc[:, -25:].to_dict('index')

        val_ids = set(map(str, split['val_idx']))
        val_ids = val_ids & val_valid
        ids = Pdict_val["id"].astype(str)
        mask = np.isin(ids, list(val_ids))
        Pval = {
            "arr": Pdict_val["arr"][mask],
            "time": Pdict_val["time"][mask],
            "length": Pdict_val["length"][mask],
            "id": Pdict_val["id"][mask],
            "mask": Pdict_val["mask"][mask]
        }
        yval = np.array([val_label[str(i)] for i in Pval["id"]])
    else:
        Ptrain, Pval, ytrain, yval = None, None, None, None

    if imputation == 'mean':
        Ptrain['arr'] = mean_imputation_v2(Ptrain, mf,0)
        Pval['arr'] = mean_imputation_v2(Pval, mf,0)

    return Ptrain, Pval, ytrain, yval

def get_eval_split(dataset='mimic', predictive_label='mort_icu', imputation =None):

    if dataset == 'mimic':
        with h5py.File("D:/4ICU/extraction/METRE/code/PDict/mimic_PDict_test.h5", "r") as f:
            Pdict_train = {
                "arr": f["value"][:],
                "time": f["time"][:],
                "length": f["length"][:],
                "id": f["id"][:],
                "mask": f["mask"][:].astype(np.float32)
            }
        with h5py.File("D:/4ICU/extraction/METRE/code/PDict/mimic_PDict_temp.h5", "r") as f:
            Pdict_val = {
                "arr": f["value"][:],
                "time": f["time"][:],
                "length": f["length"][:],
                "id": f["id"][:],
                "mask": f["mask"][:].astype(np.float32)
            }
        split = np.load("D:/4ICU/extraction/METRE/code/PDict/mimic_icu_death.npy", allow_pickle=True).item()
        label_df = pd.read_csv("D:/4ICU/extraction/METRE/code/PDict/mimic_labels.csv")
        stats = np.load("D:/4ICU/extraction/METRE/code/PDict/mimic_hdf_stats.npz")
        mf = stats["mf"]

        if predictive_label !='phenotype':
            train_valid = set(label_df.loc[label_df[predictive_label].notna(), 'stay_id'].astype(str))
            train_label = label_df.set_index(label_df['stay_id'].astype(str))[predictive_label].to_dict()
        else:
            train_valid =set(label_df.loc[label_df.iloc[:, -25:].notna().all(axis=1), 'stay_id'].astype(str))
            train_label = label_df.set_index(label_df['stay_id'].astype(str)).iloc[:, -25:].to_dict('index')

        train_ids = set(map(str, split['test_idx']))
        train_ids = train_ids & train_valid
        ids = Pdict_train["id"].astype(str)
        mask = np.isin(ids, list(train_ids))
        Ptrain = {
            "arr": Pdict_train["arr"][mask],
            "time": Pdict_train["time"][mask],
            "length": Pdict_train["length"][mask],
            "id": Pdict_train["id"][mask],
            "mask": Pdict_train["mask"][mask]
        }

        if predictive_label !='phenotype':
            ytrain = np.array([train_label[str(i)] for i in Ptrain["id"]])
        else:
            ytrain = np.array([list(train_label[str(i)].values()) for i in Ptrain["id"]])


        if predictive_label != 'phenotype':
            val_valid = set(label_df.loc[label_df[predictive_label].notna(), 'stay_id'].astype(str))
            val_label = label_df.set_index(label_df['stay_id'].astype(str))[predictive_label].to_dict()
        else:
            val_valid = set(label_df.loc[label_df.iloc[:, -25:].notna().all(axis=1), 'stay_id'].astype(str))
            val_label = label_df.set_index(label_df['stay_id'].astype(str)).iloc[:, -25:].to_dict('index')

        val_ids = set(map(str, split['temp_val']))
        val_ids = val_ids & val_valid
        ids = Pdict_val["id"].astype(str)
        mask = np.isin(ids, list(val_ids))
        Pval = {
            "arr": Pdict_val["arr"][mask],
            "time": Pdict_val["time"][mask],
            "length": Pdict_val["length"][mask],
            "id": Pdict_val["id"][mask],
            "mask": Pdict_val["mask"][mask]
        }

        if predictive_label != 'phenotype':
            yval = np.array([val_label[str(i)] for i in Pval["id"]])
        else:
            yval = np.array([list(val_label[str(i)].values()) for i in Pval["id"]])



    elif dataset == 'eicu':
        with h5py.File("D:/4ICU/extraction/METRE/code/PDict/eicu_PDict_test.h5", "r") as f:
            Pdict_train = {
                "arr": f["value"][:],
                "time": f["time"][:],
                "length": f["length"][:],
                "id": f["id"][:],
                "mask": f["mask"][:].astype(np.float32)
            }
        with h5py.File("D:/4ICU/extraction/METRE/code/PDict/eicu_PDict_temp.h5", "r") as f:
            Pdict_val = {
                "arr": f["mask"][:],
                "time": f["time"][:],
                "length": f["length"][:],
                "id": f["id"][:],
                "mask": f["mask"][:].astype(np.float32)
            }

        split = np.load("D:/4ICU/extraction/METRE/code/PDict/eicu_icu_death.npy", allow_pickle=True).item()
        label_df = pd.read_csv("D:/4ICU/extraction/METRE/code/PDict/eicu_labels.csv")
        stats = np.load("D:/4ICU/extraction/METRE/code/PDict/eicu_hdf_stats.npz")
        mf = stats["mf"]

        if predictive_label != 'phenotype':
            train_valid = set(label_df.loc[label_df[predictive_label].notna(), 'patientunitstayid'].astype(str))
            train_label = label_df.set_index(label_df['patientunitstayid'].astype(str))[predictive_label].to_dict()
        else:
            train_valid = set(label_df.loc[label_df.iloc[:, -25:].notna().all(axis=1), 'patientunitstayid'].astype(str))
            train_label = label_df.set_index(label_df['patientunitstayid'].astype(str)).iloc[:, -25:].to_dict('index')

        train_ids = set(map(str, split['test_idx']))
        train_ids = train_ids & train_valid
        ids = Pdict_train["id"].astype(str)
        mask = np.isin(ids, list(train_ids))
        Ptrain = {
            "arr": Pdict_train["arr"][mask],
            "time": Pdict_train["time"][mask],
            "length": Pdict_train["length"][mask],
            "id": Pdict_train["id"][mask],
            "mask": Pdict_train["mask"][mask]
        }

        if predictive_label != 'phenotype':
            ytrain = np.array([train_label[str(i)] for i in Ptrain["id"]])
        else:
            ytrain = np.array([list(train_label[str(i)].values()) for i in Ptrain["id"]])

        if predictive_label != 'phenotype':
            val_valid = set(label_df.loc[label_df[predictive_label].notna(), 'patientunitstayid'].astype(str))
            val_label = label_df.set_index(label_df['patientunitstayid'].astype(str))[predictive_label].to_dict()
        else:
            val_valid = set(label_df.loc[label_df.iloc[:, -25:].notna().all(axis=1), 'patientunitstayid'].astype(str))
            val_label = label_df.set_index(label_df['patientunitstayid'].astype(str)).iloc[:, -25:].to_dict('index')

        val_ids = set(map(str, split['temp_idx']))
        val_ids = val_ids & val_valid
        ids = Pdict_val["id"].astype(str)
        mask = np.isin(ids, list(val_ids))
        Pval = {
            "arr": Pdict_val["arr"][mask],
            "time": Pdict_val["time"][mask],
            "length": Pdict_val["length"][mask],
            "id": Pdict_val["id"][mask],
            "mask": Pdict_val["mask"][mask]
        }

        if predictive_label != 'phenotype':
            yval = np.array([val_label[str(i)] for i in Pval["id"]])
        else:
            yval = np.array([list(val_label[str(i)].values()) for i in Pval["id"]])

    elif dataset == 'sicdb':
        with h5py.File("D:/4ICU/extraction/METRE/code/PDict/sicdb_PDict_test.h5", "r") as f:
            Pdict_train = {
                "arr": f["value"][:],
                "time": f["time"][:],
                "length": f["length"][:],
                "id": f["id"][:],
                "mask": f["mask"][:].astype(np.float32)
            }
        with h5py.File("D:/4ICU/extraction/METRE/code/PDict/sicdb_PDict_val.h5", "r") as f:
            Pdict_val = {
                "arr": f["mask"][:],
                "time": f["time"][:],
                "length": f["length"][:],
                "id": f["id"][:],
                "mask": f["mask"][:].astype(np.float32)
            }
        split = np.load("D:/4ICU/extraction/METRE/code/PDict/sicdb_icu_death.npy", allow_pickle=True).item()
        label_df = pd.read_csv("D:/4ICU/extraction/METRE/code/PDict/sicdb_labels.csv")
        stats = np.load("D:/4ICU/extraction/METRE/code/PDict/sicdb_hdf_stats.npz")
        mf = stats["mf"]

        if predictive_label != 'phenotype':
            train_valid = set(label_df.loc[label_df[predictive_label].notna(), 'CaseID'].astype(str))
            train_label = label_df.set_index(label_df['CaseID'].astype(str))[predictive_label].to_dict()
        else:
            train_valid = set(label_df.loc[label_df.iloc[:, -25:].notna().all(axis=1), 'CaseID'].astype(str))
            train_label = label_df.set_index(label_df['CaseID'].astype(str)).iloc[:, -25:].to_dict('index')

        train_ids = set(map(str, split['test_idx']))
        train_ids = train_ids & train_valid
        ids = Pdict_train["id"].astype(str)
        mask = np.isin(ids, list(train_ids))
        Ptrain = {
            "arr": Pdict_train["arr"][mask],
            "time": Pdict_train["time"][mask],
            "length": Pdict_train["length"][mask],
            "id": Pdict_train["id"][mask],
            "mask": Pdict_train["mask"][mask]
        }

        if predictive_label != 'phenotype':
            ytrain = np.array([train_label[str(i)] for i in Ptrain["id"]])
        else:
            ytrain = np.array([list(train_label[str(i)].values()) for i in Ptrain["id"]])

        if predictive_label != 'phenotype':
            val_valid = set(label_df.loc[label_df[predictive_label].notna(), 'CaseID'].astype(str))
            val_label = label_df.set_index(label_df['CaseID'].astype(str))[predictive_label].to_dict()
        else:
            val_valid = set(label_df.loc[label_df.iloc[:, -25:].notna().all(axis=1), 'CaseID'].astype(str))
            val_label = label_df.set_index(label_df['CaseID'].astype(str)).iloc[:, -25:].to_dict('index')

        val_ids = set(map(str, split['val_idx']))
        val_ids = val_ids & val_valid
        ids = Pdict_val["id"].astype(str)
        mask = np.isin(ids, list(val_ids))
        Pval = {
            "arr": Pdict_val["arr"][mask],
            "time": Pdict_val["time"][mask],
            "length": Pdict_val["length"][mask],
            "id": Pdict_val["id"][mask],
            "mask": Pdict_val["mask"][mask]
        }
        yval = np.array([val_label[str(i)] for i in Pval["id"]])
    else:
        Ptrain, Pval, ytrain, yval = None, None, None, None

    if imputation == 'mean':
        Ptrain['arr'] = mean_imputation_v2(Ptrain, mf,0)
        Pval['arr'] = mean_imputation_v2(Pval, mf,0)

    return Ptrain, Pval, ytrain, yval

def getStats(P_tensor):
    N, T, F = P_tensor.shape
    Pf = P_tensor.transpose((2, 0, 1)).reshape(F, -1)
    mf = np.zeros((F, 1))
    stdf = np.ones((F, 1))
    eps = 1e-7
    for f in range(F):
        vals_f = Pf[f, :]
        vals_f = vals_f[vals_f > 0]
        mf[f] = np.mean(vals_f)
        stdf[f] = np.std(vals_f)
        stdf[f] = np.max([stdf[f], eps])
    return mf, stdf


def get_features_mean(X_features):
    """
    Calculate means of all time series features (36 features in P12 dataset).

    :param X_features: time series features for all samples in training set
    :return: list of means for all features
    """
    samples, timesteps, features = X_features.shape
    X = np.reshape(X_features, newshape=(samples*timesteps, features)).T
    means = []
    for row in X:
        row = row[row > 0]
        means.append(np.mean(row))
    return means

def mean_imputation_v2(Pdata, mean_features, missing_value_num):
    X_data = Pdata['arr']
    time_length = Pdata['length']
    mask = Pdata['mask']
    N, T, F = X_data.shape
    time_mask = np.arange(T)[None, :] < time_length[:, None]

    time_mask = time_mask[:, :, None]
    missing_mask = (mask == missing_value_num) & time_mask
    X_data = np.where(missing_mask,
                      mean_features.reshape(1, 1, -1),
                      X_data)

    return X_data

def mean_imputation(X_features, X_time, mean_features, missing_value_num):
    """
    Fill X_features missing values with mean values of all train samples.

    :param X_features: time series features for all samples
    :param X_time: times, when observations were measured
    :param mean_features: mean values of features from the training set
    :return: X_features, filled with mean values instead of zeros (missing observations)
    """
    time_length = []
    for times in X_time:
        if np.where(times == missing_value_num)[0].size == 0:
            time_length.append(times.shape[0])
        elif np.where(times == missing_value_num)[0][0] == 0:
            time_length.append(np.where(times == missing_value_num)[0][1])
        else:
            time_length.append(np.where(times == missing_value_num)[0][0])

    # check for inconsistency
    for i in range(len(X_features)):
        if np.any(X_features[i, time_length[i]:, :]):
            print('Inconsistency between X_features and X_time: features are measured without time stamp.')

    # impute times series features
    for i, sample in enumerate(X_features):
        X_features_relevant = sample[:time_length[i], :]
        missing_values_idx = np.where(X_features_relevant == missing_value_num)
        for row, col in zip(*missing_values_idx):
            X_features[i, row, col] = mean_features[col]

    return X_features


def forward_imputation(X_features, X_time, missing_value_num):
    """
    Fill X_features missing values with values, which are the same as its last measurement.

    :param X_features: time series features for all samples
    :param X_time: times, when observations were measured
    :return: X_features, filled with last measurements instead of zeros (missing observations)
    """
    time_length = []
    for times in X_time:
        if np.where(times == missing_value_num)[0].size == 0:
            time_length.append(times.shape[0])
        elif np.where(times == missing_value_num)[0][0] == 0:
            time_length.append(np.where(times == missing_value_num)[0][1])
        else:
            time_length.append(np.where(times == missing_value_num)[0][0])

    # impute times series features
    for i, sample in enumerate(X_features):
        for j, ts in enumerate(sample.T):   # note the transposed matrix
            first_observation = True
            current_value = -1
            for k, observation in enumerate(ts[:time_length[i]]):
                if X_features[i, k, j] == missing_value_num and first_observation:
                    continue
                elif X_features[i, k, j] != missing_value_num:
                    current_value = X_features[i, k, j]
                    first_observation = False
                elif X_features[i, k, j] == missing_value_num and not first_observation:
                    X_features[i, k, j] = current_value

    return X_features


def cubic_spline_imputation(X_features, X_time, missing_value_num):
    """
    Fill X_features missing values with cubic spline interpolation.

    :param X_features: time series features for all samples
    :param X_time: times, when observations were measured
    :return: X_features, filled with interpolated values
    """
    from scipy.interpolate import CubicSpline

    time_length = []
    for times in X_time:
        if np.where(times == missing_value_num)[0].size == 0:
            time_length.append(times.shape[0])
        elif np.where(times == missing_value_num)[0][0] == 0:
            time_length.append(np.where(times == missing_value_num)[0][1])
        else:
            time_length.append(np.where(times == missing_value_num)[0][0])

    # impute times series features
    for i, sample in enumerate(X_features):
        for j, ts in enumerate(sample.T):   # note the transposed matrix
            valid_ts = ts[:time_length[i]]
            zero_idx = np.where(valid_ts == missing_value_num)[0]
            non_zero_idx = np.nonzero(valid_ts)[0]
            y = valid_ts[non_zero_idx]

            if len(y) > 1:   # we need at least 2 observations to fit cubic spline
                x = X_time[i, :time_length[i], 0][non_zero_idx]
                x2interpolate = X_time[i, :time_length[i], 0][zero_idx]

                cs = CubicSpline(x, y)
                interpolated_ts = cs(x2interpolate)
                valid_ts[zero_idx] = interpolated_ts

                # set values before first measurement to the value of first measurement
                first_obs_index = non_zero_idx[0]
                valid_ts[:first_obs_index] = np.full(shape=first_obs_index, fill_value=valid_ts[first_obs_index])

                # set values after last measurement to the value of last measurement
                last_obs_index = non_zero_idx[-1]
                valid_ts[last_obs_index:] = np.full(shape=time_length[i] - last_obs_index, fill_value=valid_ts[last_obs_index])

                X_features[i, :time_length[i], j] = valid_ts

    return X_features


def mask_normalize(P_tensor, mf, stdf):
    """ Normalize time series variables. Missing ones are set to zero after normalization. """
    N, T, F = P_tensor.shape
    Pf = P_tensor.transpose((2,0,1)).reshape(F,-1)
    M = 1*(P_tensor>0) + 0*(P_tensor<=0)
    M_3D = M.transpose((2, 0, 1)).reshape(F, -1)
    for f in range(F):
        Pf[f] = (Pf[f]-mf[f])/(stdf[f]+1e-18)
    Pf = Pf * M_3D
    Pnorm_tensor = Pf.reshape((F,N,T)).transpose((1,2,0))
    Pfinal_tensor = np.concatenate([Pnorm_tensor, M], axis=2)
    return Pfinal_tensor


def getStats_static(P_tensor, dataset='P12'):
    N, S = P_tensor.shape
    Ps = P_tensor.transpose((1, 0))
    ms = np.zeros((S, 1))
    ss = np.ones((S, 1))

    if dataset == 'P12':
        # ['Age' 'Gender=0' 'Gender=1' 'Height' 'ICUType=1' 'ICUType=2' 'ICUType=3' 'ICUType=4' 'Weight']
        bool_categorical = [0, 1, 1, 0, 1, 1, 1, 1, 0]
    elif dataset == 'P19':
        # ['Age' 'Gender' 'Unit1' 'Unit2' 'HospAdmTime' 'ICULOS']
        bool_categorical = [0, 1, 0, 0, 0, 0]
    elif dataset == 'eICU':
        # ['apacheadmissiondx' 'ethnicity' 'gender' 'admissionheight' 'admissionweight'] -> 399 dimensions
        bool_categorical = [1] * 397 + [0] * 2

    for s in range(S):
        if bool_categorical[s] == 0:  # if not categorical
            vals_s = Ps[s, :]
            vals_s = vals_s[vals_s > 0]
            ms[s] = np.mean(vals_s)
            ss[s] = np.std(vals_s)
    return ms, ss


def mask_normalize_static(P_tensor, ms, ss):
    N, S = P_tensor.shape
    Ps = P_tensor.transpose((1, 0))

    # input normalization
    for s in range(S):
        Ps[s] = (Ps[s] - ms[s]) / (ss[s] + 1e-18)

    # set missing values to zero after normalization
    for s in range(S):
        idx_missing = np.where(Ps[s, :] <= 0)
        Ps[s, idx_missing] = 0

    # reshape back
    Pnorm_tensor = Ps.reshape((S, N)).transpose((1, 0))
    return Pnorm_tensor


def tensorize_normalize(P, y, mf, stdf):
    T, F = P[0]['arr'].shape

    P_tensor = np.zeros((len(P), T, F))
    P_time = np.zeros((len(P), T, 1))
    for i in range(len(P)):
        P_tensor[i] = P[i]['arr']
        P_time[i] = P[i]['time']
    P_tensor = mask_normalize(P_tensor, mf, stdf)
    P_tensor = torch.Tensor(P_tensor)

    P_time = torch.Tensor(P_time) / 60.0  # convert mins to hours

    y_tensor = y
    y_tensor = torch.Tensor(y_tensor[:, 0]).type(torch.LongTensor)
    return P_tensor, None, P_time, y_tensor

class PatientDataset(Dataset):
    def __init__(self, pdict_list, labels):
        self.pdict_list = pdict_list
        self.labels = labels

    def __len__(self):
        return self.pdict_list["arr"].shape[0]

    def __getitem__(self, idx):
        x = torch.tensor(self.pdict_list["arr"][idx], dtype=torch.float32)
        m = torch.tensor(self.pdict_list["mask"][idx], dtype=torch.float32)
        t = torch.tensor(self.pdict_list["time"][idx], dtype=torch.float32).squeeze()
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, m, t, y

def tensorize_normalize_other(P, y, mf, stdf):
    T, F = P[0].shape

    P_time = np.zeros((len(P), T, 1))
    for i in range(len(P)):
        tim = torch.linspace(0, T, T).reshape(-1, 1)
        P_time[i] = tim
    P_tensor = mask_normalize(P, mf, stdf)
    P_tensor = torch.Tensor(P_tensor)

    P_time = torch.Tensor(P_time) / 60.0

    y_tensor = y
    y_tensor = torch.Tensor(y_tensor[:, 0]).type(torch.LongTensor)
    return P_tensor, None, P_time, y_tensor


def masked_softmax(A, epsilon=0.000000001):
    A_max = torch.max(A, dim=1, keepdim=True)[0]
    A_exp = torch.exp(A - A_max)
    A_exp = A_exp * (A != 0).float()
    A_softmax = A_exp / (torch.sum(A_exp, dim=0, keepdim=True) + epsilon)
    return A_softmax


def random_sample(idx_0, idx_1, B, replace=False):
    """ Returns a balanced sample of tensors by randomly sampling without replacement. """
    idx0_batch = np.random.choice(idx_0, size=int(B / 2), replace=replace)
    idx1_batch = np.random.choice(idx_1, size=int(B / 2), replace=replace)
    idx = np.concatenate([idx0_batch, idx1_batch], axis=0)
    return idx


def random_sample_8(ytrain, B, replace=False):
    """ Returns a balanced sample of tensors by randomly sampling without replacement. """
    idx0_batch = np.random.choice(np.where(ytrain == 0)[0], size=int(B / 8), replace=replace)
    idx1_batch = np.random.choice(np.where(ytrain == 1)[0], size=int(B / 8), replace=replace)
    idx2_batch = np.random.choice(np.where(ytrain == 2)[0], size=int(B / 8), replace=replace)
    idx3_batch = np.random.choice(np.where(ytrain == 3)[0], size=int(B / 8), replace=replace)
    idx4_batch = np.random.choice(np.where(ytrain == 4)[0], size=int(B / 8), replace=replace)
    idx5_batch = np.random.choice(np.where(ytrain == 5)[0], size=int(B / 8), replace=replace)
    idx6_batch = np.random.choice(np.where(ytrain == 6)[0], size=int(B / 8), replace=replace)
    idx7_batch = np.random.choice(np.where(ytrain == 7)[0], size=int(B / 8), replace=replace)
    idx = np.concatenate([idx0_batch, idx1_batch, idx2_batch, idx3_batch, idx4_batch, idx5_batch, idx6_batch, idx7_batch], axis=0)
    return idx


def evaluate(model, P_tensor, P_time_tensor, P_static_tensor, batch_size=100, n_classes=2, static=1):
    model.eval()
    P_tensor = P_tensor.cuda()
    P_time_tensor = P_time_tensor.cuda()
    if static is None:
        Pstatic = None
    else:
        P_static_tensor = P_static_tensor.cuda()
        N, Fs = P_static_tensor.shape

    T, N, Ff = P_tensor.shape

    n_batches, rem = N // batch_size, N % batch_size

    out = torch.zeros(N, n_classes)
    start = 0
    for i in range(n_batches):
        P = P_tensor[:, start:start + batch_size, :]
        Ptime = P_time_tensor[:, start:start + batch_size]
        if P_static_tensor is not None:
            Pstatic = P_static_tensor[start:start + batch_size]
        lengths = torch.sum(Ptime > 0, dim=0)
        out[start:start + batch_size] = model.forward(P, Pstatic, Ptime, lengths).detach().cpu()
        start += batch_size
    if rem > 0:
        P = P_tensor[:, start:start + rem, :]
        Ptime = P_time_tensor[:, start:start + rem]
        if P_static_tensor is not None:
            Pstatic = P_static_tensor[start:start + batch_size]
        lengths = torch.sum(Ptime > 0, dim=0)
        out[start:start + rem] = model.forward(P, Pstatic, Ptime, lengths).detach().cpu()
    return out


def evaluate_standard(model, P_tensor, P_time_tensor, P_static_tensor, batch_size=100, n_classes=2, static=None):
    P_tensor = P_tensor.cuda()
    P_time_tensor = P_time_tensor.cuda()
    if static is None:
        P_static_tensor = None
    else:
        P_static_tensor = P_static_tensor.cuda()

    lengths = torch.sum(P_time_tensor > 0, dim=0)
    out = model.forward(P_tensor, P_static_tensor, P_time_tensor, lengths)
    return out


def evaluate_MTGNN(model, P_tensor, P_static_tensor, static=1, predictive_label=None):
    P_tensor = P_tensor.cuda()

    P_tensor = torch.permute(P_tensor, (1, 0, 2))
    P_tensor = torch.unsqueeze(P_tensor, dim=1)
    P_tensor = P_tensor.transpose(2, 3)

    if static is None:
        P_static_tensor = None
    else:
        P_static_tensor = P_static_tensor.cuda()

    out = model.forward(P_tensor, P_static_tensor, predictive_label=predictive_label)
    return out


def evaluate_DGM2(model, P_tensor, P_static_tensor, static=1, predictive_label=None):
    # suppose P_time is equal in all patients
    P_time = torch.arange(P_tensor.size()[0])
    P_tensor = P_tensor.cuda()
    P_tensor = torch.permute(P_tensor, (1, 0, 2))

    if static is None:
        P_static_tensor = None
    else:
        P_static_tensor = P_static_tensor.cuda()

    out = model.forward(P_tensor, P_time, P_static_tensor,  predictive_label=predictive_label)
    return out

def evaluate_ATE(model, Ptensor, Pmask, Ptime, P_static_tensor, static=1):

    Ptensor = Ptensor.cuda()
    Ptensor = torch.permute(Ptensor, (1, 0, 2))
    Pmask = Pmask.cuda()
    Pmask = torch.permute(Pmask, (1, 0, 2))

    Ptime = Ptime.cuda()
    Ptime = Ptime.transpose(0, 1)
    if static:
        P_static_tensor = P_static_tensor.cuda()
    else:
        P_static_tensor = None
    out, out1, predy, sx, sout, query = model.forward(Ptensor, Pmask, Ptime, P_static_tensor)

    return out, out1, predy, sx, sout, query

def linspace_vector(start, end, n_points):
    # start is either one value or a vector
    size = np.prod(start.size())

    assert(start.size() == end.size())
    if size == 1:
        # start and end are 1d-tensors
        res = torch.linspace(start, end, n_points)
    else:
        # start and end are vectors
        res = torch.Tensor()
        for i in range(0, start.size(0)):
            res = torch.cat((res,
                torch.linspace(start[i], end[i], n_points)),0)
        res = torch.t(res.reshape(start.size(0), n_points))
    return res


# Adam using warmup
class NoamOpt:
    "Optim wrapper that implements rate."

    def __init__(self, model_size, factor, warmup, optimizer):
        self.optimizer = optimizer
        self._step = 0
        self.warmup = warmup
        self.factor = factor
        self.model_size = model_size
        self._rate = 0

    def step(self):
        "Update parameters and rate"
        self._step += 1
        rate = self.rate()
        for p in self.optimizer.param_groups:
            p['lr'] = rate
        self._rate = rate
        self.optimizer.step()

    def rate(self, step=None):
        "Implement `lrate` above"
        if step is None:
            step = self._step
        return self.factor * \
               (self.model_size ** (-0.5) *
                min(step ** (-0.5), step * self.warmup ** (-1.5)))

    def zero_grad(self):
        self.optimizer.zero_grad()


def instance_contrastive_loss(z1, z2):
    B, T = z1.size(0), z1.size(1)
    if B == 1:
        return z1.new_tensor(0.)
    z = torch.cat([z1, z2], dim=0)  # 2B x T x C
    z = z.transpose(0, 1)  # T x 2B x C
    sim = torch.matmul(z, z.transpose(1, 2))  # T x 2B x 2B
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]  # T x 2B x (2B-1)
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)

    i = torch.arange(B, device=z1.device)
    loss = (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2
    return loss


def temporal_contrastive_loss(z1, z2):
    B, T = z1.size(0), z1.size(1)
    if T == 1:
        return z1.new_tensor(0.)
    z = torch.cat([z1, z2], dim=1)  # B x 2T x C
    sim = torch.matmul(z, z.transpose(1, 2))  # B x 2T x 2T
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]  # B x 2T x (2T-1)
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)

    t = torch.arange(T, device=z1.device)
    loss = (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2
    return loss

def sample_config(search_space,):
    config = {}
    for k, v in search_space.items():
        config[k] = random.choice(v)
    return config

def save_config(config, save_dir):

    path = os.path.join(save_dir, "config.json")

    with open(path, "w") as f:
        json.dump(config, f, indent=4)


def compute_roc(y_true, y_pred, num_classes):
    if num_classes != 25:
        auc = roc_auc_score(y_true, y_pred)
        auprc = average_precision_score(y_true, y_pred)
    else:
        auc = roc_auc_score(y_true, y_pred, average="macro")
        auprc = average_precision_score(y_true, y_pred, average="macro")
    return auc, auprc


def bootstrap_metrics(y_true, y_pred, num_classes, n_boot=100):
    n = len(y_true)
    aucs, auprcs = [], []

    for _ in range(n_boot):
        idx = np.random.choice(n, n, replace=True)

        if num_classes !=25:
            auc = roc_auc_score(y_true[idx], y_pred[idx])
            auprc = average_precision_score(y_true[idx], y_pred[idx])
        else:
            auc = roc_auc_score(y_true[idx], y_pred[idx], average="macro")
            auprc = average_precision_score(y_true[idx], y_pred[idx], average="macro")

        aucs.append(auc)
        auprcs.append(auprc)

    return np.array(aucs), np.array(auprcs)


def get_stats(arr):
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "ci_95_low": float(np.percentile(arr, 2.5)),
        "ci_95_high": float(np.percentile(arr, 97.5)),
    }


def save_experiment_result(
    base_dir,
    model_name,
    dataset,
    task,
    ratio,
    split,
    y_true,
    y_pred,
    num_classes,
    n_boot=100
):
    # ===== 1. 创建目录 =====
    save_dir = os.path.join(base_dir, model_name)
    os.makedirs(save_dir, exist_ok=True)

    # ===== 2. 计算指标 =====
    auroc, auprc = compute_roc(y_true, y_pred, num_classes)

    # ===== 3. bootstrap =====
    aucs, auprcs = bootstrap_metrics(y_true, y_pred, num_classes, n_boot)

    # ===== 4. 构造结果 =====
    result = {
        "meta": {
            "model": model_name,
            "dataset": dataset,
            "task": task,
            "ratio": ratio,
            "split": split,
            "n_bootstrap": n_boot
        },
        "metrics": {
            "AUROC": {
                "point": float(auroc),
                "stats": get_stats(aucs),
                "bootstrap": aucs.tolist()
            },
            "AUPRC": {
                "point": float(auprc),
                "stats": get_stats(auprcs),
                "bootstrap": auprcs.tolist()
            }
        },
        "raw": {
            "y_true": y_true.tolist(),
            "y_pred": y_pred.tolist()
        }
    }

    # ===== 5. 文件命名 =====
    filename = f"{dataset}_{task}_ratio{ratio}_split{split}.json"
    save_path = os.path.join(save_dir, filename)

    # ===== 6. 保存 =====
    with open(save_path, "w") as f:
        json.dump(result, f, indent=4)

    print(f"Saved: {save_path}")

