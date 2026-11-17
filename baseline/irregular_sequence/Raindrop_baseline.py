import os
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import time
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, average_precision_score, precision_score, recall_score, f1_score
from models_rd import *
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import warnings
from utils_phy12 import *
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")


def one_hot(y_):
    y_ = y_.reshape(len(y_))

    y_ = [int(x) for x in y_]
    n_values = np.max(y_) + 1
    return np.eye(n_values)[np.array(y_, dtype=np.int32)]


def generate_global_structure(data, K=10):
    observations = data[:, :, :36]
    cos_sim = torch.zeros([observations.shape[0], 36, 36])
    for row in tqdm(range(observations.shape[0])):
        unit = observations[row].T
        cos_sim_unit = cosine_similarity(unit)
        cos_sim[row] = torch.from_numpy(cos_sim_unit)

    ave_sim = torch.mean(cos_sim, dim=0)
    index = torch.argsort(ave_sim, dim=0)
    index_K = index < K
    global_structure = index_K * ave_sim
    global_structure = masked_softmax(global_structure)
    return global_structure


def diffuse(unit, N=10):
    n_time = unit.shape[-1]
    keep = n_time//N -1
    unit = unit[:, :keep*N].reshape([-1, keep, N])
    return torch.max(unit, dim=-1).values


torch.manual_seed(1)


aggreg = 'mean'
#此处在forward中取走了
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

predictive_label = 'mort_icu'
d_inp = 51
MAX = 100
d_static = 0
num_epochs = 50
learning_rate = 0.01
batch_size = 64
d_ob = 4
d_model = 51 * d_ob
nhid = 2 * d_model
nlayers = 1
nhead = 2
dropout = 0.2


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

            lengths = torch.sum(t > 0, dim=0)
            outputs, local_structure_regularization, _ = model.forward(x, None, t, lengths)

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


def run_all_experiments(exp_root):



    for exp_dir in os.listdir(exp_root):

        if not exp_dir.startswith("raindrop"):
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
        global_structure = torch.ones(d_inp, d_inp)
        sensor_wise_mask = False  # 不会用到data mask
        model = Raindrop_v2(d_inp, d_model, nhead, nhid, nlayers, dropout, max_len,
                            d_static, MAX, 0.5, aggreg, n_classes, global_structure,
                            sensor_wise_mask=sensor_wise_mask, static=False)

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

def main_raindrop_baseline(dataset, predictive_label, train_flag):
    if train_flag:
        exp_name = "raindrop"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        save_dir = os.path.join("experiments", f"{exp_name}_{dataset}_{predictive_label}_{timestamp}")
        ckpt_dir = os.path.join(save_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)

        log_path = os.path.join(save_dir, "finetune.txt")
        with open(log_path, "w") as f:
            f.write("epoch train_loss train_auroc train_auprc val_loss val_auroc val_auprc\n")

        Ptrain, Pval, ytrain, yval = get_data_split(dataset=dataset, predictive_label=predictive_label)
        print(Ptrain['arr'].shape[0], Pval['arr'].shape[0], ytrain.shape[0], yval.shape[0])

        train_dataset = PatientDataset(Ptrain, ytrain)
        val_dataset   = PatientDataset(Pval, yval)


        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        global_structure = torch.ones(d_inp, d_inp)
        sensor_wise_mask = False #不会用到data mask
        model = Raindrop_v2(d_inp, d_model, nhead, nhid, nlayers, dropout, max_len,
                            d_static, MAX, 0.5, aggreg, n_classes, global_structure,
                            sensor_wise_mask=sensor_wise_mask, static=False)

        model = model.cuda()

        criterion = torch.nn.BCEWithLogitsLoss().cuda()

        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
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
                if predictive_label != 'phenotype':
                    y = y.unsqueeze(1)

                x = x.permute(1,0,2)
                t = t.permute(1,0)

                lengths = torch.sum(t > 0, dim=0)
                outputs, local_structure_regularization, _ = model.forward(x, None, t, lengths)

                optimizer.zero_grad()
                loss = criterion(outputs, y)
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

                    lengths = torch.sum(t > 0, dim=0)
                    outputs, local_structure_regularization, _ = model.forward(x, None, t, lengths)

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

train_flag = False
if __name__ == "__main__":

    datasets = ['mimic']
    for dataset in datasets:
        if train_flag:
            task = list(get_tasks_for_dataset(dataset).keys())
            for predictive_label in task:
                if predictive_label != 'phenotype':
                    n_classes = 1
                else:
                    n_classes = 25

                main_raindrop_baseline(dataset, predictive_label, train_flag)

        else:
            exp_root = r"D:\MoE\project1\baseline\irregular_sequence\experiments\mimic_raindrop"
            run_all_experiments(exp_root)
