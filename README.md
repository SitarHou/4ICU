## Included workflows

- `scripts/main.py`: original pretraining entry point.
- `scripts/main_labeled.py`: original fine-tuning entry point.
- `models/`: encoder, loss functions, training, fine-tuning and metrics.
- `datasets/dataset.py`: data loading, view construction and batching.
- `configs/`: model settings, task weights, label ratios and training utilities.
- `ablations/pretrain_v2_ablation/`: ablation pretraining, fine-tuning and result export.
- `baseline/`: all baseline Python source files and the tabular baseline notebook from the original baseline directory, including the model definitions, training/evaluation entry points and local helper modules. See `baseline/README.md`.
