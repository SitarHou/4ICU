import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.metrics import average_precision_score
from models import TransformerModel, TransformerModel2
from utils_phy12 import *
from tqdm import tqdm
import os
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")


#没有使用mask，在forward中取出来
def one_hot(y_):
    y_ = y_.reshape(len(y_))
    y_ = [int(x) for x in y_]
    n_values = np.max(y_) + 1
    return np.eye(n_values)[np.array(y_, dtype=np.int32)]

torch.manual_seed(1)

dataset = 'mimic'
predictive_label = 'mort_icu'
if dataset == 'mimic':
    max_len = 250
elif dataset == 'eicu':
    max_len = 250
elif dataset == 'sicdb_60min':
    max_len = 76
else:
    max_len = 60*24

aggreg = 'mean'
imputation  = None

d_inp = 51
MAX = 100
d_static = 0
num_epochs = 100
batch_size = 128

d_model = 51
#mimic config

config = {
    "lr": 0.0001,
    "nhead": 1,
    "nlayers": 4,
    "nhid": 256
}

search_space = {
    "lr": [1e-5, 1e-4, 1e-3,1e-2],
    "nhead": [1],
    "nlayers": [2, 3, 4],
    "nhid": [64, 128, 256,512]
}
dropout = 0.3

if predictive_label !='phenotype':
    n_classes = 1
else:
    n_classes = 25

def evaluate(model, loader, predictive_label):
    model.eval()
    with torch.no_grad():
        epoch_probs = []
        epoch_labels = []

        for x, _, t, y in loader:

            x = x.cuda()
            t = t.cuda()
            y = y.cuda().float()

            if predictive_label != 'phenotype':
                y = y.unsqueeze(1)

            x = x.permute(1, 0, 2)
            t = t.permute(1, 0)

            outputs = evaluate_standard(model, x, t, None)


            if predictive_label != "phenotype":
                probs = torch.sigmoid(outputs).squeeze(1)

            elif predictive_label == "phenotype":
                probs = torch.sigmoid(outputs)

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

        if not exp_dir.startswith("transformer"):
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

        test_dataset = PatientDataset(Ptest, ytest)
        temp_dataset = PatientDataset(Ptemp, ytemp)

        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        temp_loader = DataLoader(temp_dataset, batch_size=batch_size, shuffle=False)

        # ========= build model =========
        model = TransformerModel2(d_inp, d_model, config["nhead"], config["nhid"], config["nlayers"], dropout, max_len,
                                  d_static, MAX, 0.5, aggreg, n_classes, static=False)

        model = model.cuda()

        model.load_state_dict(torch.load(best_model_path))
        model.eval()

        # ========= test =========
        test_auroc, test_auprc, test_labels, test_probs = evaluate(model, test_loader, predictive_label)

        # ========= temp =========
        temp_auroc, temp_auprc, temp_labels, temp_probs = evaluate(model, temp_loader, predictive_label)

        # ========= save =========
        save_experiment_result(r"D:\MoE\project1\baseline\irregular_sequence\experiments", model_name, dataset, predictive_label, 100, 'test', test_labels, test_probs,
                               n_classes, n_boot=100)
        save_experiment_result(r"D:\MoE\project1\baseline\irregular_sequence\experiments", model_name, dataset, predictive_label, 100, 'temp', temp_labels, temp_probs,
                               n_classes, n_boot=100)


        print("Test AUROC:", test_auroc, "AUPRC:", test_auprc)
        print("Temp AUROC:", temp_auroc, "AUPRC:", temp_auprc)


def main_transformer_baseline(dataset, predictive_label, train_flag, search_flag, config):
    if train_flag:
        if search_flag:
            run_num = 10
            num_epochs = 20
            config = sample_config(search_space)
            print(config)
        else:
            run_num = 1
            num_epochs = 50

        Ptrain, Pval, ytrain, yval = get_data_split(dataset=dataset, predictive_label=predictive_label, imputation=aggreg)
        print(Ptrain['arr'].shape[0], Pval['arr'].shape[0], ytrain.shape[0], yval.shape[0])

        train_dataset = PatientDataset(Ptrain, ytrain)
        val_dataset   = PatientDataset(Pval, yval)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        pos_weight = get_tasks_for_dataset(dataset)[predictive_label]

        for run_id in range(run_num):
            exp_name = "transformer"
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            if imputation:
                save_dir = os.path.join("experiments",
                                        f"{exp_name}_{dataset}_{predictive_label}_{imputation}_{run_id}_{timestamp}")
            else:
                save_dir = os.path.join("experiments", f"{exp_name}_{dataset}_{predictive_label}_{run_id}_{timestamp}")
            print(save_dir)

            ckpt_dir = os.path.join(save_dir, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)

            log_path = os.path.join(save_dir, "finetune.txt")
            with open(log_path, "w") as f:
                f.write("epoch train_loss train_auroc train_auprc val_loss val_auroc val_auprc\n")

            save_config(config, save_dir)
            model = TransformerModel2(d_inp, d_model, config["nhead"], config["nhid"], config["nlayers"], dropout, max_len,
                                                      d_static, MAX, 0.5, aggreg, n_classes, static=False)

            model = model.cuda()

            pos_weight = torch.tensor(pos_weight).cuda()
            criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight).cuda()

            optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1,
                                                                   patience=1, threshold=0.0001, threshold_mode='rel',
                                                                   cooldown=0, min_lr=1e-8, eps=1e-08)

            patience = 5
            best_val_auroc = 0
            early_stop_counter = 0
            best_epoch = 0
            for epoch in range(num_epochs):
                model.train()
                epoch_probs = []
                epoch_labels = []
                total_loss = 0

                progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")

                for x, _, t, y in progress_bar:

                    x = x.cuda()
                    t = t.cuda()
                    y = y.cuda().float()

                    if predictive_label!='phenotype':
                        y = y.unsqueeze(1)

                    x = x.permute(1,0,2)
                    t = t.permute(1,0)

                    outputs = evaluate_standard(model, x, t, None)

                    loss = criterion(outputs, y)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item()

                    if predictive_label != "phenotype":
                        probs = torch.sigmoid(outputs).squeeze(1)

                    elif predictive_label == "phenotype":
                        probs = torch.sigmoid(outputs)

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
                    val_loss = 0

                    for x, _, t, y in val_loader:

                        x = x.cuda()
                        t = t.cuda()
                        y = y.cuda().float()

                        if predictive_label != 'phenotype':
                            y = y.unsqueeze(1)

                        x = x.permute(1, 0, 2)
                        t = t.permute(1, 0)

                        outputs = evaluate_standard(model, x, t, None)

                        loss = criterion(outputs, y)

                        val_loss += loss.item()

                        if predictive_label != "phenotype":
                            probs = torch.sigmoid(outputs).squeeze(1)

                        elif predictive_label == "phenotype":
                            probs = torch.sigmoid(outputs)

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
                    val_loss = val_loss / len(val_loader)

                print(f"Epoch {epoch}")
                print(f"Train Loss {avg_loss:.4f} AUROC {auroc:.4f} AUPRC {auprc:.4f}")
                print(f"Val   Loss {val_loss:.4f} AUROC {val_auroc:.4f} AUPRC {val_auprc:.4f}")

                ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch}.pt")
                torch.save(model.state_dict(), ckpt_path)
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

                    main_transformer_baseline(dataset, predictive_label, train_flag, search_flag, config)
        else:
            exp_root = r"D:\MoE\project1\baseline\irregular_sequence\experiments\mimic_transformer"

            run_all_experiments(exp_root, config)

