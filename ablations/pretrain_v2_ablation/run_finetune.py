import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch_geometric.llm.utils import preprocess_triplet

try:
    from .config import AblationConfig, VALID_MODEL_VARIANTS
    from .data import get_loader, get_tasks_for_dataset
    from .finetune import AblationFineTuner, load_ablation_pretrained_model
    from .utils import create_run_dir, dump_json, set_seed
except ImportError:
    from ablations.pretrain_v2_ablation.config import AblationConfig, VALID_MODEL_VARIANTS
    from ablations.pretrain_v2_ablation.data import get_loader, get_tasks_for_dataset
    from ablations.pretrain_v2_ablation.finetune import AblationFineTuner, load_ablation_pretrained_model
    from ablations.pretrain_v2_ablation.utils import create_run_dir, dump_json, set_seed

def parse_args():
    parser = argparse.ArgumentParser(description="Standalone fine-tuning for pretrain_v2 ablation models.")
    parser.add_argument("--model", dest="model_variant", default="zero_value", choices=sorted(VALID_MODEL_VARIANTS))
    parser.add_argument("--dataset", default="mimic")
    parser.add_argument("--resolution", default="10")
    parser.add_argument("--data-root", default=r"D:\4ICU")
    parser.add_argument("--finetune-ckpt", default=None)
    parser.add_argument("--output-root", default="ablations/pretrain_v2_ablation/finetune_outputs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratios", type=float, nargs="+", default=[1.0])
    parser.add_argument("--freeze-encoder", action="store_true", default=True)
    parser.add_argument("--no-freeze-encoder", dest="freeze_encoder", action="store_false")
    parser.add_argument("--train-moe", action="store_true", default=True)
    parser.add_argument("--no-train-moe", dest="train_moe", action="store_false")
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--intermediate-size", type=int, default=128)
    parser.add_argument("--num-hidden-layers", type=int, default=4)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--num-experts-per-tok", type=int, default=2)
    parser.add_argument("--num-attention-heads", type=int, default=4)
    parser.add_argument("--num-key-value-heads", type=int, default=4)
    parser.add_argument("--finetune-patience", type=int, default=5)
    parser.add_argument("--eval-only", action="store_true")
    return parser.parse_args()


def _resolve_checkpoint_path(path_str):
    if not path_str:
        return None
    path = Path(path_str)
    if path.is_dir():
        candidate = path / "checkpoints" / "best_model.pt"
        if candidate.exists():
            return candidate
    return path


def _to_serializable(obj):
    if isinstance(obj, dict):
        return {key: _to_serializable(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(value) for value in obj]
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _evaluate_and_save(tuner, model, split_loaders, exp_dir: Path):
    eval_summary = {}
    for split_name, loader in split_loaders.items():
        metrics = tuner.evaluate(model, loader, split=split_name, return_predictions=True)
        predictions = metrics.pop("predictions", None)
        metrics.pop("_monitor_auroc", None)
        metrics.pop("_monitor_auprc", None)
        eval_summary[split_name] = _to_serializable(metrics)
        if predictions is not None:
            torch.save(predictions, exp_dir / f"{split_name}_predictions.pt")
    dump_json(eval_summary, exp_dir / "evaluation_summary.json")
    return eval_summary


def main():
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_root) / f"data_{args.dataset}"
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    config = AblationConfig(
        model_variant=args.model_variant,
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
        finetune_epochs=args.epochs,
        finetune_lr=args.lr,
        finetune_weight_decay=args.weight_decay,
        freeze_encoder=args.freeze_encoder,
        finetune_train_moe=args.train_moe,
        finetune_patience=args.finetune_patience,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset_tasks = get_tasks_for_dataset(args.dataset)

    finetune_ckpt = _resolve_checkpoint_path(args.finetune_ckpt)

    if args.eval_only and finetune_ckpt is None:
        raise ValueError("--eval-only requires --finetune-ckpt")

    for ratio in args.ratios:
        for task, weight in dataset_tasks.items():
            if args.eval_only:
                loaded = torch.load(finetune_ckpt, map_location=device, weights_only=False)
                ckpt_task = loaded.get("task")
                if ckpt_task is None:
                    raise KeyError(f"Task not found in checkpoint: {finetune_ckpt}")
                if task != ckpt_task:
                    continue
                exp_name = finetune_ckpt.parent.parent if finetune_ckpt.parent.name == "checkpoints" else finetune_ckpt.parent
            else:
                run_dir = create_run_dir(config.output_root, config.dataset, config.resolution, f"{config.model_variant}_ft")
                exp_name = run_dir.parent / f"{run_dir.name}_{task}_w{weight}_r{int(ratio * 100)}"
                run_dir.rename(exp_name)

            print(f"\n===== Fine-tuning task: {task} | ratio: {ratio} =====")
            print(f"Run directory: {exp_name}")

            train_loader, val_loader, test_loader, temp_loader = get_loader(
                data_dir=data_dir,
                cache_size=config.cache_size,
                batch_size=config.batch_size,
                bucket_boundaries=config.bucket_boundaries,
                lab_keys=list(dataset_tasks.keys()),
                ratio=ratio,
                seed=args.seed,
                task=task,
            )

            pretrain_ckpt = r"D:\MoE\project1\ablations\pretrain_v2_ablation\ablations\pretrain_v2_ablation\outputs\mimic_10min_zero_value_20260330_185652\checkpoints\best_epoch_29.pt"
            base_model = load_ablation_pretrained_model(pretrain_ckpt, config=config, device=device)
            tuner = AblationFineTuner(base_model, task, config, device=device)

            if args.eval_only:
                model, loaded_ckpt = tuner.load_finetuned_checkpoint(str(finetune_ckpt))
                score = float(loaded_ckpt.get("loss", 0.0))
            else:
                model, score = tuner.fine_tune(
                    train_loader,
                    val_loader,
                    pos_weight=weight,
                    save_path=str(exp_name / "checkpoints"),
                    log_path=str(exp_name / "finetune_log.txt"),
                )


            evaluation = _evaluate_and_save(
                tuner,
                model,
                {
                    "val": val_loader,
                    "test": test_loader,
                    "external": temp_loader,
                },
                exp_name,
            )
            if args.eval_only:
                return


if __name__ == "__main__":
    main()
