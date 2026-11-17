# Baseline code inventory

All 18 Python files in the original baseline source directories are included, plus the tabular notebook. Experiment output directories, patient data, weights and cached notebook copies are excluded.

| Baseline | Entry point or source | Model implementation |
| --- | --- | --- |
| Transformer / TransformerModel2 | irregular_sequence/Transformer_baseline.py | irregular_sequence/models.py |
| GRU-D | irregular_sequence/GRU-D_baseline.py | irregular_sequence/models.py |
| ATENet | irregular_sequence/ATENet_baseline.py | irregular_sequence/models.py |
| DGM2 | irregular_sequence/DGM2_baseline.py | irregular_sequence/models.py |
| MTGNN | irregular_sequence/MTGNN_baseline.py | irregular_sequence/models.py, layer.py |
| MTSFormer | irregular_sequence/MTSFormer_baseline.py | irregular_sequence/models.py |
| SEFT | irregular_sequence/SEFT_baseline.py | irregular_sequence/models.py |
| Raindrop | irregular_sequence/Raindrop_baseline.py | irregular_sequence/models_rd.py, Ob_propagation.py, transformer_conv.py |
| mTAND | irregular_sequence/mTAND/mTAND_baseline.py | irregular_sequence/mTAND/models.py, utils.py |
| LSTM | regular_sequence/lstm_baseline.py | Model definitions only; no separate training entry point exists in this source directory |

Shared irregular-sequence utilities are in `irregular_sequence/utils_phy12.py`. Local imports such as `from models import ...` refer to files beside each entry script. Preserve the directory structure and invoke the original scripts by their file paths from the corresponding script directory; do not replace these imports with the project's main-model package. Inspect paths and runtime arguments before execution; scripts can start training or evaluation at top level.

`requirements_baselines.txt` adds the external packages referenced by baseline code. PyTorch graph extension packages must be compatible with the selected Torch/CUDA installation. No environment installation or model execution was performed during this source-only cleanup.

The tabular notebook is retained as an experimental source notebook, not presented as a verified run-all workflow. Its last cell (cell 18, counting from 1) contains the original incomplete call `model = train_xgb_binary(, y_train)`. The preceding multi-task loop also calls the four-argument training function with two arguments. Earlier MIMIC and eICU loading cells overwrite shared variables, so they represent selectable experiments. These existing issues were documented without changing experimental code. Notebook outputs were cleared only in this copy; original results remain untouched.

Cleaning removes disabled code and obsolete run notes, while retaining code-block explanations, tensor shapes, source attribution and typing/tool directives that can affect development tools. All baseline Python files pass syntax compilation, and their executable ASTs match the originals. This does not constitute validation of numerical results or end-to-end training.
