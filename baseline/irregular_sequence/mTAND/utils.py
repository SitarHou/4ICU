# pylint: disable=E1101
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, confusion_matrix

import numpy as np

from sklearn import model_selection
from sklearn import metrics
from sklearn.metrics import precision_score, recall_score, f1_score
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score

import numpy as np
import pandas as pd
import h5py

import json
import yaml
import random
import os

def sample_config(search_space,):
    config = {}
    for k, v in search_space.items():
        config[k] = random.choice(v)
    return config

def save_config(config, save_dir):

    path = os.path.join(save_dir, "config.json")

    with open(path, "w") as f:
        json.dump(config, f, indent=4)

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def get_tasks_for_dataset(dataset):
    cfg = load_yaml(r"D:\MoE\project1\configs\datasets.yaml")
    return cfg[dataset]   # dict: {task: weight}



def random_sample(idx_0, idx_1, batch_size):
    """
    Returns a balanced sample by randomly sampling without replacement.

    :param idx_0: indices of negative samples
    :param idx_1: indices of positive samples
    :param batch_size: batch size
    :return: indices of balanced batch of negative and positive samples
    """
    idx0_batch = np.random.choice(idx_0, size=int(batch_size / 2), replace=False)
    idx1_batch = np.random.choice(idx_1, size=int(batch_size / 2), replace=False)
    idx = np.concatenate([idx0_batch, idx1_batch], axis=0)
    return idx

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

    return Ptrain, Pval, ytrain, yval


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

    return Ptrain, Pval, ytrain, yval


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



