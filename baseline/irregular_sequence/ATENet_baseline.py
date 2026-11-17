from runpy import run_module

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, average_precision_score, precision_score, recall_score, f1_score
from models import *
from utils_phy12 import *
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
import argparse
import random
from tqdm import tqdm
import time
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")


#需要mask
def fix_seed(rseed):
    random.seed(rseed)
    np.random.seed(rseed)
    os.environ["PYTHONHASHSEED"] = str(rseed)
    torch.manual_seed(rseed)
    torch.cuda.manual_seed(rseed)
    torch.cuda.manual_seed_all(rseed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

fix_seed(0)

def one_hot(y_):
    # Function to encode output labels from number indexes
    # e.g.: [[5], [0], [3]] --> [[0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]]
    y_ = y_.reshape(len(y_))

    y_ = [int(x) for x in y_]
    n_values = np.max(y_) + 1
    return np.eye(n_values)[np.array(y_, dtype=np.int32)]

def logspace(start, end, steps):
    values = torch.linspace(start, end, steps)
    log_values = torch.exp(values)
    log_values = (log_values - log_values.min()) / (log_values.max() - log_values.min())
    return log_values

def reverse_logspace(start, end, steps):
    log_values = torch.linspace(start, end, steps)
    reversed_values = torch.exp(log_values.flip(0))
    reversed_values = (reversed_values - reversed_values.min()) / (reversed_values.max() - reversed_values.min())
    reversed_values = (reversed_values - 1).abs()
    return reversed_values

def random_masking(irr_mask, mask_ratio):
    irr_mask = irr_mask
    temp = torch.full((irr_mask.size(0), irr_mask.size(1)), mask_ratio)
    temp = (1 - torch.bernoulli(temp))
    temp = temp.repeat_interleave(irr_mask.size(-1), dim=-1).view(irr_mask.size())
    mask = irr_mask.clone() * temp
    return mask.cuda()

device = "cuda:0"
torch.manual_seed(1)

#固定参数

dataset = 'mimic'
if dataset == 'mimic':
    max_len = 250
elif dataset == 'eicu':
    max_len = 250
elif dataset == 'sicdb_60min':
    max_len = 76
else:
    max_len = 60*24
aggreg = 'mean'
predictive_label = 'phenotype'

#固定参数
d_inp = 51
MAX = 100
d_static = 0
dropout = 0.3
cl_type = 'both'
learn_emb = True
batch_size = 4
embed_time = 128
#config
config = {
    "lr": 0.001,
    "hidden": 16,
    "num_heads": 2,
    "alpha": 0.01,
    "beta": 0.01,
}

#random search
search_space = {
    "lr": [1e-4, 1e-3,1e-2],
    "num_heads": [1, 2, 4],
    "hidden": [16, 32, 64],
    "alpha": [0.1, 0.01],
    "beta": [0.1, 0.01]
}

def evaluate(model, loader, predictive_label):
    model.eval()

    with torch.no_grad():
        epoch_probs = []
        epoch_labels = []

        for x, m, t, y in loader:
            x = x.cuda()
            m = m.cuda()
            t = t.cuda()
            y = y.cuda().float()

            if predictive_label != 'phenotype':
                y = y.unsqueeze(1)

            x = x.permute(1, 0, 2)
            m = m.permute(1, 0, 2)
            t = t.permute(1, 0)

            out, out1, pred_y, sx, sout, query = evaluate_ATE(model, x, m, t, None, static=None)


            if predictive_label != "phenotype":
                probs = torch.sigmoid(pred_y).squeeze(1)

            elif predictive_label == "phenotype":
                probs = torch.sigmoid(pred_y)

            epoch_probs.append(probs.detach().cpu())
            epoch_labels.append(y.detach().cpu())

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

        if not exp_dir.startswith("atenet"):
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

        best_model_path =  os.path.join(full_dir, "best_model.pt")

        if not os.path.exists(best_model_path):
            print("No best model, skip")
            continue

        # ========= load data =========

        Ptest, Ptemp, ytest, ytemp = get_eval_split(dataset, predictive_label)

        test_dataset = PatientDataset(Ptest, ytest)
        temp_dataset = PatientDataset(Ptemp, ytemp)

        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        temp_loader = DataLoader(temp_dataset, batch_size=batch_size, shuffle=False)

        # ========= build model =========
        model = ATE(d_inp, d_static, config["hidden"], embed_time=embed_time, learn_emb=learn_emb,
                    num_heads=config["num_heads"], device=device, n_classes=n_classes, static=False).to(device)

        model.load_state_dict(torch.load(best_model_path))
        model.eval()

        # ========= test =========
        test_auroc, test_auprc, test_labels, test_probs = evaluate(model, test_loader, predictive_label)

        # ========= temp =========
        temp_auroc, temp_auprc, temp_labels, temp_probs = evaluate(model, temp_loader, predictive_label)

        # ========= save =========
        save_experiment_result(r"D:\MoE\project1\baseline\irregular_sequence\experiments", model_name, dataset, predictive_label, 100, 'test', test_labels, test_probs, n_classes, n_boot=100)
        save_experiment_result(r"D:\MoE\project1\baseline\irregular_sequence\experiments", model_name, dataset, predictive_label, 100, 'temp', temp_labels, temp_probs, n_classes,n_boot=100)


        print("Test AUROC:", test_auroc, "AUPRC:", test_auprc)
        print("Temp AUROC:", temp_auroc, "AUPRC:", temp_auprc)

def main_atenet_baseline(dataset, predictive_label, train_flag, search_flag, config):
    if train_flag:
        #random search or train model
        if search_flag:
            run_num = 10
            num_epochs = 20
            config = sample_config(search_space)
        else:
            run_num = 1
            num_epochs = 50

        #data loader
        Ptrain, Pval, ytrain, yval = get_data_split(dataset=dataset, predictive_label=predictive_label)
        print(Ptrain['arr'].shape[0], Pval['arr'].shape[0], ytrain.shape[0], yval.shape[0])

        train_dataset = PatientDataset(Ptrain, ytrain)
        val_dataset   = PatientDataset(Pval, yval)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
        val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        pos_weight = get_tasks_for_dataset(dataset)[predictive_label]
        #model training
        for run_id in range(run_num):
            exp_name = "atenet"
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            save_dir = os.path.join("experiments", f"{exp_name}_{dataset}_{predictive_label}_{run_id}_{timestamp}")
            ckpt_dir = os.path.join(save_dir, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)

            log_path = os.path.join(save_dir, "finetune.txt")
            with open(log_path, "w") as f:
                f.write("epoch train_loss train_auroc train_auprc val_loss val_auroc val_auprc\n")


            save_config(config, save_dir)
            model = ATE(d_inp, d_static, config["hidden"], embed_time=embed_time, learn_emb=learn_emb,
                               num_heads=config["num_heads"], device=device, n_classes=n_classes, static=False).to(device)

            model = model.cuda()

            pos_weight = torch.tensor(pos_weight).to(device)
            criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight).cuda()

            optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1,
                                                                   patience=1, threshold=0.0001, threshold_mode='rel',
                                                                   cooldown=0, min_lr=1e-8, eps=1e-08)
            bce_criterion = nn.BCELoss().cuda()

            patience = 3
            best_val_auroc = 0
            early_stop_counter = 0
            best_epoch = 0

            for epoch in range(num_epochs):
                model.train()
                epoch_probs = []
                epoch_labels = []
                total_loss = 0

                progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")

                for x, m, t, y in progress_bar:
                    x = x.cuda()
                    m = m.cuda()
                    t = t.cuda()
                    y = y.cuda().float()

                    if predictive_label != 'phenotype':
                        y = y.unsqueeze(1)

                    x = x.permute(1, 0, 2)
                    m = m.permute(1, 0, 2)
                    t = t.permute(1, 0)

                    out, out1, pred_y, sx, sout, query = evaluate_ATE(model, x, m, t, None, static=None)
                    optimizer.zero_grad()
                    ce_loss = criterion(pred_y, y)

                    # Temporal consistency regularization
                    if cl_type == 'both':
                        cl_loss = temporal_contrastive_loss(out, out1) + instance_contrastive_loss(out, out1)
                    elif cl_type == 'instance':
                        cl_loss = instance_contrastive_loss(out, out1)
                    elif cl_type == 'temporal':
                        cl_loss = temporal_contrastive_loss(out, out1)

                    bce_loss = bce_criterion(sout, sx)

                    # Optimization
                    optimizer.zero_grad()
                    loss = ce_loss + config["alpha"] * cl_loss + config["beta"] * bce_loss
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()

                    if predictive_label != "phenotype":
                        probs = torch.sigmoid(pred_y).squeeze(1)

                    elif predictive_label == "phenotype":
                        probs = torch.sigmoid(pred_y)

                    epoch_probs.append(probs.detach().cpu())
                    epoch_labels.append(y.detach().cpu())

                epoch_probs = torch.cat(epoch_probs).numpy()
                epoch_labels = torch.cat(epoch_labels).numpy()

                if predictive_label != "phenotype":
                    auroc = roc_auc_score(epoch_labels, epoch_probs)
                    auprc = average_precision_score(epoch_labels, epoch_probs)

                elif predictive_label == "phenotype":
                    auroc = roc_auc_score(epoch_labels, epoch_probs, average="macro")
                    auprc = average_precision_score(epoch_labels, epoch_probs, average="macro")

                avg_loss = total_loss / len(train_loader)

                model.eval()

                with torch.no_grad():
                    epoch_probs = []
                    epoch_labels = []
                    total_val_loss = 0

                    for x, m, t, y in val_loader:
                        x = x.cuda()
                        m = m.cuda()
                        t = t.cuda()
                        y = y.cuda().float()

                        if predictive_label != 'phenotype':
                            y = y.unsqueeze(1)

                        x = x.permute(1, 0, 2)
                        m = m.permute(1, 0, 2)
                        t = t.permute(1, 0)

                        out, out1, pred_y, sx, sout, query = evaluate_ATE(model, x, m, t, None, static=None)
                        optimizer.zero_grad()
                        val_ce_loss = criterion(pred_y, y)

                        # Temporal consistency regularization
                        if cl_type == 'both':
                            val_cl_loss = temporal_contrastive_loss(out, out1) + instance_contrastive_loss(out,
                                                                                                                   out1)
                        elif cl_type == 'instance':
                            val_cl_loss = instance_contrastive_loss(out, out1)
                        elif cl_type == 'temporal':
                            val_cl_loss = temporal_contrastive_loss(out, out1)

                        val_bce_loss = bce_criterion(sout, sx)

                        # Optimization
                        val_loss = val_ce_loss + config["alpha"] * val_cl_loss + config["beta"] * val_bce_loss

                        total_val_loss += val_loss.item()

                        if predictive_label != "phenotype":
                            probs = torch.sigmoid(pred_y).squeeze(1)

                        elif predictive_label == "phenotype":
                            probs = torch.sigmoid(pred_y)

                        epoch_probs.append(probs.detach().cpu())
                        epoch_labels.append(y.detach().cpu())

                    epoch_probs = torch.cat(epoch_probs).numpy()
                    epoch_labels = torch.cat(epoch_labels).numpy()

                    if predictive_label != "phenotype":
                        val_auroc = roc_auc_score(epoch_labels, epoch_probs)
                        val_auprc = average_precision_score(epoch_labels, epoch_probs)

                    elif predictive_label == "phenotype":
                        val_auroc = roc_auc_score(epoch_labels, epoch_probs, average="macro")
                        val_auprc = average_precision_score(epoch_labels, epoch_probs, average="macro")

                    scheduler.step(val_auroc)
                    total_val_loss = total_val_loss / len(val_loader)

                print(f"Epoch {epoch}")
                print(f"Train Loss {avg_loss:.4f} AUROC {auroc:.4f} AUPRC {auprc:.4f}")
                print(f"Val   Loss {total_val_loss:.4f} AUROC {val_auroc:.4f} AUPRC {val_auprc:.4f}")

                ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch}.pt")
                torch.save(model.state_dict(), ckpt_path)
                with open(log_path, "a") as f:
                    f.write(
                        f"{epoch} "
                        f"{avg_loss:.4f} {auroc:.4f} {auprc:.4f} "
                        f"{total_val_loss:.4f} {val_auroc:.4f} {val_auprc:.4f}\n"
                    )
                # ===== Early Stopping =====
                if (val_auroc -best_val_auroc)>0.01:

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


if __name__ == "__main__":
    train_flag = False
    search_flag = False

    datasets = ['mimic']
    task = list(get_tasks_for_dataset(dataset).keys())
    for dataset in datasets:
        if train_flag:

            for predictive_label in task:
                if predictive_label != 'phenotype':
                    n_classes = 1
                else:
                    n_classes = 25
                main_atenet_baseline(dataset, predictive_label, train_flag, search_flag, config)
        else:
            exp_root = r"D:\MoE\project1\baseline\irregular_sequence\experiments\mimic_atenet"

            run_all_experiments(exp_root, config)
