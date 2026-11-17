from models import GRUD,GRUD_batch
import torch
import numpy as np
import pandas as pd
import os
import math
import warnings
import itertools
import numbers
import torch.utils.data as utils
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, roc_auc_score, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.metrics import average_precision_score
from utils_phy12 import *
from tqdm import tqdm
from datetime import datetime

def one_hot(y_):
    # Function to encode output labels from number indexes
    # e.g.: [[5], [0], [3]] --> [[0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]]
    y_ = y_.reshape(len(y_))

    y_ = [int(x) for x in y_]
    n_values = np.max(y_) + 1
    return np.eye(n_values)[np.array(y_, dtype=np.int32)]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def eval_gru_d(model, eval_dataloader, predictive_label):

    label, pred = [], []
    model.eval()
    for eval_data, eval_label in eval_dataloader:

        y_pred = model(eval_data)
        if predictive_label != "phenotype":
            y_pred = y_pred.squeeze(1)

        y_pred = torch.sigmoid(y_pred)
        pred.append(y_pred.detach().cpu())
        label.append(eval_label.detach().cpu())

    pred = torch.cat(pred).numpy()
    label = torch.cat(label).numpy()

    if predictive_label != "phenotype":
        auroc = roc_auc_score(label, pred)
        auprc = average_precision_score(label, pred)

    elif predictive_label == "phenotype":
        auroc = roc_auc_score(label, pred, average="macro")
        auprc = average_precision_score(label, pred, average="macro")

    return auroc, auprc, label, pred


def test_gru_d(exp_root, config):



    for exp_dir in os.listdir(exp_root):

        if not exp_dir.startswith("grud"):
            continue

        full_dir = os.path.join(exp_root, exp_dir)

        if not os.path.isdir(full_dir):
            continue

        print("Processing:", exp_dir)

        parts = exp_dir.split("_")

        model_name = parts[0]
        dataset = parts[1]
        predictive_label = "_".join(parts[2:-3])

        if predictive_label != 'phenotype':
            output_size = 1
        else:
            output_size = 25

        best_model_path = os.path.join(full_dir, "best_model.pt")

        if not os.path.exists(best_model_path):
            print("No best model, skip")
            continue


        if dataset == 'mimic':
            test_data = np.load('D:/4ICU/extraction/METRE/code/PDict/mimic_test_dataset.npy')
            test_label = np.load("D:/4ICU/extraction/METRE/code/PDict/mimic_test_label.npy")
            temp_data = np.load('D:/4ICU/extraction/METRE/code/PDict/mimic_temp_dataset.npy')
            temp_label = np.load("D:/4ICU/extraction/METRE/code/PDict/mimic_temp_label.npy")
            x_mean = torch.Tensor(np.load("D:/4ICU/extraction/METRE/code/PDict/mimic_x_mean_aft_nor.npy"))
            lst = ['mortality_48h', 'mortality_30d', 'mort_icu', 'mort_hosp', 'readmission_30', 'los_3d', 'los_7d']
        elif dataset == 'eicu':
            test_data = np.load('D:/4ICU/extraction/METRE/code/PDict/eicu_test_dataset.npy')
            test_label = np.load("D:/4ICU/extraction/METRE/code/PDict/eicu_test_label.npy")
            temp_data = np.load('D:/4ICU/extraction/METRE/code/PDict/eicu_temp_dataset.npy')
            temp_label = np.load("D:/4ICU/extraction/METRE/code/PDict/eicu_temp_label.npy")
            x_mean = torch.Tensor(np.load("D:/4ICU/extraction/METRE/code/PDict/eicu_x_mean_aft_nor.npy"))
            lst = ['mortality_48h', 'mort_icu', 'mort_hosp', 'los_3d','los_7d']
        elif dataset == 'sicdb':
            test_data = np.load('D:/4ICU/extraction/METRE/code/PDict/sicdb_test_dataset.npy')
            test_label = np.load("D:/4ICU/extraction/METRE/code/PDict/sicdb_test_label.npy")
            temp_data = np.load('D:/4ICU/extraction/METRE/code/PDict/sicdb_temp_dataset.npy')
            temp_label = np.load("D:/4ICU/extraction/METRE/code/PDict/sicdb_temp_label.npy")
            x_mean = torch.Tensor(np.load("D:/4ICU/extraction/METRE/code/PDict/eicu_x_mean_aft_nor.npy"))

        if predictive_label in lst:
            idx = lst.index(predictive_label)
            y_test = test_label[~np.isnan(test_label[:, idx])]
            test_data = test_data[~np.isnan(test_label[:, idx])]
            y_temp = temp_label[~np.isnan(temp_label[:, idx])]
            temp_data = temp_data[~np.isnan(temp_label[:, idx])]
            test_label = y_test[:, idx]
            temp_label = y_temp[:, idx]

        else:
            y_test = test_label[~np.isnan(test_label[:, -25:]).any(axis=1)]
            test_data = test_data[~np.isnan(test_label[:, -25:]).any(axis=1)]
            y_temp = temp_label[~np.isnan(temp_label[:, -25:]).any(axis=1)]
            temp_data = temp_data[~np.isnan(temp_label[:, -25:]).any(axis=1)]
            test_label = y_test[:, -25:]
            temp_label = y_temp[:, -25:]


        test_data, test_label = torch.Tensor(test_data), torch.Tensor(test_label)
        temp_data, temp_label = torch.Tensor(temp_data), torch.Tensor(temp_label)

        # tensor to dataset
        test_dataset = utils.TensorDataset(test_data, test_label)
        temp_dataset = utils.TensorDataset(temp_data, temp_label)

        test_dataloader = utils.DataLoader(test_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        temp_dataloader = utils.DataLoader(temp_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        model = GRUD_batch(input_size=input_size, hidden_size=config["hidden_size"], output_size=output_size,x_mean=x_mean)

        model.load_state_dict(torch.load(best_model_path))
        model.eval()

        test_auroc, test_auprc, test_labels, test_probs = eval_gru_d(model, test_dataloader, predictive_label)
        temp_auroc, temp_auprc, temp_labels, temp_probs = eval_gru_d(model, temp_dataloader, predictive_label)

        # ========= save =========
        save_experiment_result(r"D:\MoE\project1\baseline\irregular_sequence\experiments", model_name, dataset, predictive_label, 100, 'test', test_labels, test_probs,
                               output_size, n_boot=100)
        save_experiment_result(r"D:\MoE\project1\baseline\irregular_sequence\experiments", model_name, dataset, predictive_label, 100, 'temp', temp_labels, temp_probs,
                               output_size, n_boot=100)


        print("Test AUROC:", test_auroc, "AUPRC:", test_auprc)
        print("Temp AUROC:", temp_auroc, "AUPRC:", temp_auprc)


def train_gru_d(input_size, config, output_size, num_layers, dropout, n_epochs, dataset, run_num):
    pos_weight = get_tasks_for_dataset(dataset)[predictive_label]

    for run_id in range(run_num):
        exp_name = "grud"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        save_dir = os.path.join("experiments", f"{exp_name}_{dataset}_{predictive_label}_{run_id}_{timestamp}")
        ckpt_dir = os.path.join(save_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)

        log_path = os.path.join(save_dir, "finetune.txt")
        with open(log_path, "w") as f:
            f.write("epoch train_loss train_auroc train_auprc val_loss val_auroc val_auprc\n")

        save_config(config, save_dir)

        if dataset == 'mimic':
            train_data = np.load('D:/4ICU/extraction/METRE/code/PDict/mimic_train_dataset.npy')
            train_label = np.load("D:/4ICU/extraction/METRE/code/PDict/mimic_train_label.npy")
            dev_data = np.load('D:/4ICU/extraction/METRE/code/PDict/mimic_val_dataset.npy')
            dev_label = np.load("D:/4ICU/extraction/METRE/code/PDict/mimic_val_label.npy")
            x_mean = torch.Tensor(np.load("D:/4ICU/extraction/METRE/code/PDict/mimic_x_mean_aft_nor.npy"))
            lst = ['mortality_48h', 'mortality_30d', 'mort_icu', 'mort_hosp', 'readmission_30', 'los_3d', 'los_7d']
        elif dataset == 'eicu':
            train_data = np.load('D:/4ICU/extraction/METRE/code/PDict/eicu_train_dataset.npy')
            train_label = np.load("D:/4ICU/extraction/METRE/code/PDict/eicu_train_label.npy")
            dev_data = np.load('D:/4ICU/extraction/METRE/code/PDict/eicu_val_dataset.npy')
            dev_label = np.load("D:/4ICU/extraction/METRE/code/PDict/eicu_val_label.npy")
            x_mean = torch.Tensor(np.load("D:/4ICU/extraction/METRE/code/PDict/eicu_x_mean_aft_nor.npy"))
            lst = ['mortality_48h', 'mort_icu', 'mort_hosp', 'los_3d','los_7d']
        elif dataset == 'sicdb':
            train_data = np.load('D:/4ICU/extraction/METRE/code/PDict/sicdb_train_dataset.npy')
            train_label = np.load("D:/4ICU/extraction/METRE/code/PDict/sicdb_train_label.npy")
            dev_data = np.load('D:/4ICU/extraction/METRE/code/PDict/sicdb_val_dataset.npy')
            dev_label = np.load("D:/4ICU/extraction/METRE/code/PDict/sicdb_val_label.npy")
            x_mean = torch.Tensor(np.load("D:/4ICU/extraction/METRE/code/PDict/sicdb_x_mean_aft_nor.npy"))

        if predictive_label in lst:
            idx = lst.index(predictive_label)
            y_train = train_label[~np.isnan(train_label[:, idx])]
            train_data = train_data[~np.isnan(train_label[:, idx])]
            y_dev = dev_label[~np.isnan(dev_label[:, idx])]
            dev_data = dev_data[~np.isnan(dev_label[:, idx])]
            train_label = y_train[:, idx]
            dev_label = y_dev[:, idx]

        else:
            y_train = train_label[~np.isnan(train_label[:, -25:]).any(axis=1)]
            train_data = train_data[~np.isnan(train_label[:, -25:]).any(axis=1)]
            y_dev = dev_label[~np.isnan(dev_label[:, -25:]).any(axis=1)]
            dev_data = dev_data[~np.isnan(dev_label[:, -25:]).any(axis=1)]
            train_label = y_train[:, -25:]
            dev_label = y_dev[:, -25:]


        train_data, train_label = torch.Tensor(train_data), torch.Tensor(train_label)
        dev_data, dev_label = torch.Tensor(dev_data), torch.Tensor(dev_label)

        # tensor to dataset
        train_dataset = utils.TensorDataset(train_data, train_label)
        dev_dataset = utils.TensorDataset(dev_data, dev_label)

        batch_size = 128
        train_dataloader = utils.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
        dev_dataloader = utils.DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=True)

        model = GRUD_batch(input_size=input_size, hidden_size=config["hidden_size"], output_size=output_size,x_mean=x_mean)

        old_state_dict = {}
        for key in model.state_dict():
            old_state_dict[key] = model.state_dict()[key].clone()

        pos_weight = torch.tensor(pos_weight)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1,
                                                               patience=1, threshold=0.0001, threshold_mode='rel',
                                                               cooldown=0, min_lr=1e-8, eps=1e-08)

        print('\n------------------\nRUN %d: Training started\n------------------')
        patience = 5
        best_val_auroc = 0
        early_stop_counter = 0
        best_epoch = 0

        for epoch in range(n_epochs):
            # train the model
            losses, acc = [], []
            label, pred = [], []
            y_pred_col = []
            model.train()

            progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{n_epochs}")

            for train_data, train_label in progress_bar:
                # Zero the parameter gradients
                optimizer.zero_grad()


                y_pred = model(train_data)
                if predictive_label != "phenotype":
                    y_pred = y_pred.squeeze(1)
                loss = criterion(y_pred, train_label)
                y_pred = torch.sigmoid(y_pred)
                pred.append(y_pred.detach().cpu())
                label.append(train_label.detach().cpu())
                losses.append(loss.item())

                loss.backward()
                optimizer.step()

            pred = torch.cat(pred).numpy()
            label = torch.cat(label).numpy()

            if predictive_label != "phenotype":
                auroc = roc_auc_score(label, pred)
                auprc = average_precision_score(label, pred)

            elif predictive_label == "phenotype":
                auroc = roc_auc_score(label, pred, average="macro")
                auprc = average_precision_score(label, pred, average="macro")


            train_loss = np.mean(losses)

            # save new params
            new_state_dict = {}
            for key in model.state_dict():
                new_state_dict[key] = model.state_dict()[key].clone()

            # compare params
            for key in old_state_dict:
                if (old_state_dict[key] == new_state_dict[key]).all():
                    print('Not updated in {}'.format(key))

            # validation loss
            losses, acc = [], []
            val_label, val_pred = [], []
            model.eval()
            for dev_data, dev_label in dev_dataloader:

                y_pred = model(dev_data)
                if predictive_label != "phenotype":
                    y_pred = y_pred.squeeze(1)
                loss = criterion(y_pred, dev_label)

                y_pred = torch.sigmoid(y_pred)
                val_pred.append(y_pred.detach().cpu())
                val_label.append(dev_label.detach().cpu())
                losses.append(loss.item())



            val_pred = torch.cat(val_pred).numpy()
            val_label = torch.cat(val_label).numpy()

            if predictive_label != "phenotype":
                val_auroc = roc_auc_score(val_label, val_pred)
                val_auprc = average_precision_score(val_label, val_pred)

            elif predictive_label == "phenotype":
                val_auroc = roc_auc_score(val_label, val_pred, average="macro")
                val_auprc = average_precision_score(val_label, val_pred, average="macro")

            dev_loss = np.mean(losses)
            scheduler.step(val_auroc)  # reduce learning rate when this metric has stopped improving

            print(f"Epoch {epoch}")
            print(f"Train Loss {train_loss:.4f} AUROC {auroc:.4f} AUPRC {auprc:.4f}")
            print(f"Val   Loss {dev_loss :.4f} AUROC {val_auroc:.4f} AUPRC {val_auprc:.4f}")

            ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch}.pt")
            torch.save(model.state_dict(), ckpt_path)
            with open(log_path, "a") as f:
                f.write(
                    f"{epoch} "
                    f"{train_loss:.4f} {auroc:.4f} {auprc:.4f} "
                    f"{dev_loss:.4f} {val_auroc:.4f} {val_auprc:.4f}\n"
                )

            # ===== Early Stopping =====
            if val_auroc > best_val_auroc:

                best_val_auroc = val_auroc
                best_epoch = epoch
                early_stop_counter = 0
                torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pt"))
            else:
                early_stop_counter += 1

            if early_stop_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                print(f"Best epoch: {best_epoch}  Best Val AUROC: {best_val_auroc:.4f}")
                break

if __name__ == '__main__':

    #固定参数
    input_size = 51
    num_layers = 49  # num of step or layers base on the paper / number of hidden states
    dropout = 0.1  # dropout_type : Moon, Gal, mloss
    batch_size = 128

    config = {
        "lr": 0.0001,
        "hidden_size": 32
    }

    search_space = {
        "lr": [1e-4, 1e-3, 1e-2],
        "hidden_size": [32, 64, 128, 256],
    }

    train_flag = False
    search_flag = False
    datasets = ['mimic']
    predictive_label = 'mort_icu'


    for dataset in datasets:
        if train_flag:
            task = list(get_tasks_for_dataset(dataset).keys())
            for predictive_label in task:
                if predictive_label !='phenotype':
                    output_size = 1
                else:
                    output_size = 25

                if train_flag:
                    if search_flag:
                        run_num = 10
                        n_epochs = 20
                        config = sample_config(search_space)
                    else:
                        run_num = 1
                        n_epochs = 50
                train_gru_d(input_size, config, output_size, num_layers, dropout, n_epochs, dataset, run_num)
        else:
            exp_root = r"D:\MoE\project1\baseline\irregular_sequence\experiments\mimic_grud"
            test_gru_d(exp_root, config)