import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import time
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix, average_precision_score, precision_score, recall_score, f1_score
from random import SystemRandom
import models
import utils
from utils import  *
from tqdm import tqdm
from datetime import datetime
import os
import warnings
warnings.filterwarnings("ignore")


def build_dataset(Pdict, y):

    vals = torch.tensor(Pdict["arr"], dtype=torch.float32)
    mask = torch.tensor(Pdict["mask"], dtype=torch.float32)
    tt   = torch.tensor(Pdict["time"], dtype=torch.float32)

    tmax = tt.max(dim=1, keepdim=True)[0]
    tt = tt / (tmax + 1e-8)
    tt = tt.unsqueeze(-1)

    X = torch.cat([vals, mask, tt], dim=2)

    y = torch.tensor(y, dtype=torch.float32)

    return TensorDataset(X, y)



batch_size = 32
#固定参数
dim = 51
embed_time=128
learn_emb=True
freq=10

config = {
    "lr": 0.001,
    "rec_hidden": 128,
    "num_heads": 1
}

#random search
search_space = {
    "lr": [1e-5],
    "num_heads": [2],
    "rec_hidden": [32, 64, 128]
}
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def eva_model(model, loader, predictive_label):
    model.eval()

    with torch.no_grad():
        epoch_probs = []
        epoch_labels = []

        for batch, label in loader:
            batch, label = batch.to(device), label.to(device)
            batch_len = batch.shape[0]
            observed_data, observed_mask, observed_tp \
                = batch[:, :, :dim], batch[:, :, dim:2 * dim], batch[:, :, -1]
            out = model(torch.cat((observed_data, observed_mask), 2), observed_tp)

            probs = torch.sigmoid(out)
            epoch_probs.append(probs.detach().cpu())
            epoch_labels.append(label.detach().cpu())

        epoch_probs = torch.cat(epoch_probs).numpy()
        epoch_labels = torch.cat(epoch_labels).numpy()

        if predictive_label != "phenotype":
            auroc = roc_auc_score(epoch_labels, epoch_probs)
            auprc = average_precision_score(epoch_labels, epoch_probs)

        elif predictive_label == "phenotype":
            auroc = roc_auc_score(epoch_labels, epoch_probs, average="macro")
            auprc = average_precision_score(epoch_labels, epoch_probs, average="macro")

    return auroc, auprc, epoch_labels, epoch_probs


def run_all_experiments(exp_root, config):



    for exp_dir in os.listdir(exp_root):

        if not exp_dir.startswith("mtand"):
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
            n_classes = 1
        else:
            n_classes = 25

        best_model_path = os.path.join(full_dir, "best_model.pt")

        if not os.path.exists(best_model_path):
            print("No best model, skip")
            continue

        # ========= load data =========
        Ptest, Ptemp, ytest, ytemp = get_eval_split(dataset, predictive_label)

        test_dataset = build_dataset(Ptest, ytest)
        temp_dataset = build_dataset(Ptemp, ytemp)

        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        temp_loader = DataLoader(temp_dataset, batch_size=batch_size, shuffle=False)

        # ========= build model =========
        model = models.enc_mtan_classif(
            dim, torch.linspace(0, 1., 128), config["rec_hidden"], embed_time, config["num_heads"],
            learn_emb, freq, device=device, n_classes=n_classes).to(device)

        model.load_state_dict(torch.load(best_model_path))
        model.eval()

        # ========= test =========
        test_auroc, test_auprc, test_labels, test_probs = eva_model(model, test_loader, predictive_label)

        # ========= temp =========
        temp_auroc, temp_auprc, temp_labels, temp_probs = eva_model(model, temp_loader, predictive_label)

        # ========= save =========
        save_experiment_result(r"D:\MoE\project1\baseline\irregular_sequence\experiments", model_name, dataset, predictive_label, 100, 'test', test_labels, test_probs,
                               n_classes, n_boot=100)
        save_experiment_result(r"D:\MoE\project1\baseline\irregular_sequence\experiments", model_name, dataset, predictive_label, 100, 'temp', temp_labels, temp_probs,
                               n_classes, n_boot=100)


        print("Test AUROC:", test_auroc, "AUPRC:", test_auprc)
        print("Temp AUROC:", temp_auroc, "AUPRC:", temp_auprc)
def main_mtand_baseline(dataset, predictive_label, train_flag, search_flag, config):

    if train_flag:
        if search_flag:
            run_num = 10
            num_epochs = 20
            config = sample_config(search_space)
        else:
            run_num = 1
            num_epochs = 50

        Ptrain, Pval, ytrain, yval = get_data_split(dataset=dataset, predictive_label=predictive_label)
        print(Ptrain['arr'].shape[0], Pval['arr'].shape[0], ytrain.shape[0], yval.shape[0])

        train_dataset = build_dataset(Ptrain, ytrain)
        val_dataset   = build_dataset(Pval, yval)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        pos_weight = get_tasks_for_dataset(dataset)[predictive_label]

        for run_id in range(run_num):
            exp_name = "mtand"
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            save_dir = os.path.join("experiments", f"{exp_name}_{dataset}_{predictive_label}_{run_id}_{timestamp}")
            ckpt_dir = os.path.join(save_dir, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)

            log_path = os.path.join(save_dir, "finetune.txt")
            with open(log_path, "w") as f:
                f.write("epoch train_loss train_auroc train_auprc val_loss val_auroc val_auprc\n")

            save_config(config, save_dir)

            rec = models.enc_mtan_classif(
                dim, torch.linspace(0, 1., 128), config["rec_hidden"], embed_time, config["num_heads"],
                learn_emb, freq, device=device, n_classes=n_classes).to(device)

            params = (list(rec.parameters()))
            if rec == 0:
                print('parameters:', utils.count_parameters(rec))

            pos_weight = torch.tensor(pos_weight).to(device)
            criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight).cuda()

            optimizer = torch.optim.Adam(params, lr=config["lr"])
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1,
                                                                   patience=1, threshold=0.0001, threshold_mode='rel',
                                                                   cooldown=0, min_lr=1e-8, eps=1e-08)

            patience = 5
            best_val_auroc = 0
            early_stop_counter = 0
            best_epoch = 0
            for epoch in range(num_epochs):

                epoch_probs = []
                epoch_labels = []
                total_loss = 0

                progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")

                for train_batch, label in progress_bar:

                    train_batch, label = train_batch.to(device), label.to(device)
                    batch_len = train_batch.shape[0]
                    observed_data, observed_mask, observed_tp \
                        = train_batch[:, :, :dim], train_batch[:, :, dim:2 * dim], train_batch[:, :, -1]
                    out = rec(torch.cat((observed_data, observed_mask), 2), observed_tp)

                    if predictive_label != 'phenotype':
                        label = label.unsqueeze(1)

                    loss = criterion(out, label)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    probs = torch.sigmoid(out)
                    epoch_probs.append(probs.detach().cpu())
                    epoch_labels.append(label.detach().cpu())

                    total_loss += loss.item()

                epoch_probs = torch.cat(epoch_probs).numpy()
                epoch_labels = torch.cat(epoch_labels).numpy()

                avg_loss = total_loss / len(train_loader)

                if predictive_label != "phenotype":
                    auroc = roc_auc_score(epoch_labels, epoch_probs)
                    auprc = average_precision_score(epoch_labels, epoch_probs)

                elif predictive_label == "phenotype":
                    auroc = roc_auc_score(epoch_labels, epoch_probs, average="macro")
                    auprc = average_precision_score(epoch_labels, epoch_probs, average="macro")

                with torch.no_grad():
                    epoch_probs = []
                    epoch_labels = []
                    val_loss = 0

                    progress_bar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")

                    for val_batch, label in progress_bar:
                        val_batch, label = val_batch.to(device), label.to(device)
                        batch_len = val_batch.shape[0]
                        observed_data, observed_mask, observed_tp \
                            = val_batch[:, :, :dim], val_batch[:, :, dim:2 * dim], val_batch[:, :, -1]
                        out = rec(torch.cat((observed_data, observed_mask), 2), observed_tp)

                        if predictive_label != 'phenotype':
                            label = label.unsqueeze(1)

                        loss = criterion(out, label)
                        probs = torch.sigmoid(out)
                        epoch_probs.append(probs.detach().cpu())
                        epoch_labels.append(label.detach().cpu())

                        val_loss += loss.item()

                    epoch_probs = torch.cat(epoch_probs).numpy()
                    epoch_labels = torch.cat(epoch_labels).numpy()

                    val_loss = val_loss / len(val_loader)

                    if predictive_label != "phenotype":
                        val_auroc = roc_auc_score(epoch_labels, epoch_probs)
                        val_auprc = average_precision_score(epoch_labels, epoch_probs)

                    elif predictive_label == "phenotype":
                        val_auroc = roc_auc_score(epoch_labels, epoch_probs, average="macro")
                        val_auprc = average_precision_score(epoch_labels, epoch_probs, average="macro")

                scheduler.step(val_auroc)
                print(f"Epoch {epoch}")
                print(f"Train Loss {avg_loss:.4f} AUROC {auroc:.4f} AUPRC {auprc:.4f}")
                print(f"Val   Loss {val_loss:.4f} AUROC {val_auroc:.4f} AUPRC {val_auprc:.4f}")

                ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch}.pt")
                torch.save(rec.state_dict(), ckpt_path)
                with open(log_path, "a") as f:
                    f.write(
                        f"{epoch} "
                        f"{avg_loss:.4f} {auroc:.4f} {auprc:.4f} "
                        f"{val_loss:.4f} {val_auroc:.4f} {val_auprc:.4f}\n"
                    )

                # ===== Early Stopping =====
                if val_auroc > best_val_auroc:

                    best_val_auroc = val_auroc
                    best_epoch = epoch
                    early_stop_counter = 0
                    torch.save(rec.state_dict(), os.path.join(save_dir, "best_model.pt"))
                else:
                    early_stop_counter += 1

                if early_stop_counter >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    print(f"Best epoch: {best_epoch}  Best Val AUROC: {best_val_auroc:.4f}")
                    break

if __name__ == "__main__":
    train_flag =  False
    search_flag = False

    datasets = ['mimic']

    for dataset in datasets:
        task = list(get_tasks_for_dataset(dataset).keys())
        for predictive_label in task:
            if predictive_label != 'phenotype':
                n_classes = 1
            else:
                n_classes = 25
            if train_flag:
                main_mtand_baseline(dataset, predictive_label, train_flag, search_flag, config)

    else:
        exp_root = r"D:\MoE\project1\baseline\irregular_sequence\mTAND\experiments"
        run_all_experiments(exp_root,config)

