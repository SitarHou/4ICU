import argparse
from pathlib import Path

import torch

try:
    from .config import AblationConfig, VALID_MODEL_VARIANTS
    from .data import get_loader, get_tasks_for_dataset
    from .model import AblationPretrainModel
    from .trainer import AblationTrainer
    from .utils import create_run_dir, set_seed
except ImportError:
    from ablations.pretrain_v2_ablation.config import AblationConfig, VALID_MODEL_VARIANTS
    from ablations.pretrain_v2_ablation.data import get_loader, get_tasks_for_dataset
    from ablations.pretrain_v2_ablation.model import AblationPretrainModel
    from ablations.pretrain_v2_ablation.trainer import AblationTrainer
    from ablations.pretrain_v2_ablation.utils import create_run_dir, set_seed


DEFAULT_BUCKETS = {
    "30": [300, 400, 500, 600, 700, 800],
    "15": [400, 500, 600, 650, 700, 750, 800, 900],
    "10": [600, 800, 900, 950, 1000, 1100, 1200],
    "60": [100, 150, 200, 250, 300, 350, 400],
}


def parse_args():
    parser = argparse.ArgumentParser(description="Standalone ablation pretraining for pretrain_v2.")
    parser.add_argument("--model", dest="model_variant", default="zero_time", choices=sorted(VALID_MODEL_VARIANTS))
    parser.add_argument("--dataset", default="mimic")
    parser.add_argument("--resolution", default="10", help="minutes, such as 10/15/30/60")
    parser.add_argument("--data-root", default=r"D:\4ICU")
    parser.add_argument("--output-root", default="ablations/pretrain_v2_ablation/outputs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--intermediate-size", type=int, default=128)
    parser.add_argument("--num-hidden-layers", type=int, default=4)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--num-experts-per-tok", type=int, default=2)
    parser.add_argument("--num-attention-heads", type=int, default=4)
    parser.add_argument("--num-key-value-heads", type=int, default=4)
    return parser.parse_args()


def main():
    for variant in VALID_MODEL_VARIANTS:
        print(f"Model variant: {variant}")

        args = parse_args()
        set_seed(args.seed)
        data_dir = Path(args.data_root) / f"data_{args.dataset}"
        if not data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")

        config = AblationConfig(
            model_variant= variant, #args.model_variant,
            dataset=args.dataset,
            resolution=args.resolution,
            data_root=args.data_root,
            output_root=args.output_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            num_hidden_layers=args.num_hidden_layers,
            num_experts=args.num_experts,
            num_experts_per_tok=args.num_experts_per_tok,
            num_attention_heads=args.num_attention_heads,
            num_key_value_heads=args.num_key_value_heads,
            bucket_boundaries=[100, 150, 200, 250, 300, 350, 400],
        )

        dataset_tasks = get_tasks_for_dataset(args.dataset)
        train_loader, val_loader, _, _ = get_loader(
            data_dir=data_dir,
            cache_size=config.cache_size,
            batch_size=config.batch_size,
            bucket_boundaries=config.bucket_boundaries,
            lab_keys=list(dataset_tasks.keys()),
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AblationPretrainModel(config).to(device)

        run_dir = create_run_dir(config.output_root, config.dataset, config.resolution, config.model_variant)
        print(f"Run directory: {run_dir}")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

        trainer = AblationTrainer(
            model=model,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            config=config,
            run_dir=run_dir,
            device=device,
        )
        trainer.train()


if __name__ == "__main__":
    main()
