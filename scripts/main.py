from torch.utils.checkpoint import checkpoint
from models.trainer import *
from datasets.dataset import *
from configs.dir_path import *
from models.pretrain_v2 import *
from configs.configuration import *
from configs.training_utils import *

if __name__ == "__main__":
    set_seed(42)
    from pathlib import Path
    import sys

    # 检查是否有预训练数据
    data_dir = DATA_DIR
    if not Path(data_dir).exists():
        print(f"Error: data_dir not exist: {data_dir}")
        sys.exit(1)

    DATASET = "sicdb"  # mimic/eicu/sicdb
    for res in ['30','15','10']:
        data_dir = Path(r"D:\4ICU") / f"data_{DATASET}_{res}min"
        dataset_tasks = get_tasks_for_dataset(DATASET)
        exp_dir = create_experiment(OUTPUT_DIR, name=None)
        log_file = os.path.join(exp_dir, "pretrain_log.txt")
        os.makedirs(exp_dir, exist_ok=True)

        if res == "30":
            milestones = [300, 400, 500, 600, 700, 800]

        elif res == "15":
            milestones = [400, 500, 600, 650, 700, 750, 800, 900]

        elif res == "10":
            milestones = [600, 800, 900, 950, 1000, 1100, 1200]

        train_loader, val_loader, _, _ = get_loader(data_dir=data_dir, cache_size=50, batch_size=8,
                                                    bucket_boundaries=milestones,
                                                    lab_keys=list(dataset_tasks.keys()))

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        config = Config()
        encoder = Model(config).to(device)

        print(f"Model Params: {sum(p.numel() for p in encoder.parameters()) / 1e6:.2f}M")

        trainer = Trainer(encoder, train_loader, val_loader, log_file, config)
        check_patch = os.path.join(exp_dir, "checkpoints")
        trainer.pretrain(save_path = os.path.join(check_patch, "pretrain_model.pt"))

