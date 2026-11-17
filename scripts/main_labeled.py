from torch.utils.checkpoint import checkpoint
import models.finetune_model
from models.trainer_labeled import *
from datasets.dataset import *
from configs.dir_path import *
from models.pretrain_model import *
from configs.configuration import *
from pathlib import Path
from configs.training_utils import *
import sys
if __name__ == "__main__":
    set_seed(42)

    DATASET = "sicdb"  #mimic/eicu/sicdb
    res = "60"
    data_dir = Path(r"D:\4ICU") / f"data_{DATASET}_{res}min"
    print(data_dir)
    if not Path(data_dir).exists():
        print(f"Error: data_dir not exist: {data_dir}")
        sys.exit(1)

    config = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset_tasks = get_tasks_for_dataset("sicdb")
    exp_cfg = load_yaml(r"D:\MoE\project1\configs\experiment.yaml")
    ratios = exp_cfg["finetune_ratios"]
    seed = exp_cfg["random_seed"]
    DATASET_path = f"{DATASET}_{res}min"
    for ratio in ratios:
        for task, weight in dataset_tasks.items():
            base_exp_dir = create_experiment(OUTPUT_DIR, name=None)
            base_exp_name = os.path.basename(base_exp_dir)
            exp_name = build_exp_name(
                base=base_exp_dir,
                dataset=DATASET_path,
                task=task,
                weight=weight,
                ratio=ratio
            )

            print(f"\n===== Fine-tuning task: {task} =====")
            print(f"Running experiment: {exp_name}")
            os.rename(base_exp_dir, exp_name)
            pretrain_ckpt = r"D:\MoE\project1\experiments\pretrain_model\exp_20260311_103506_sicdb_60min\checkpoints\pretrain_model.pt_epoch48.pt"
            base_model = load_pretrained_model(pretrain_ckpt, config=config, device='cuda')
            train_loader, val_loader, test_loader, temp_loader = get_loader(data_dir=data_dir, cache_size=50, batch_size = 64 , lab_keys=list(dataset_tasks.keys()),ratio=ratio, seed=seed,task=task)
            check_path = os.path.join(exp_name, "checkpoints")
            log_path = os.path.join(exp_name, "finetune_log.txt")
            print(check_path)
            model = copy.deepcopy(base_model)
            fine = FineTuner(model, task, config)
            model, score = fine.fine_tune(train_loader, val_loader, pos_weight=weight, save_path=check_path, log_path=log_path)

