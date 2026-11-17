from pathlib import Path

#数据存放路径
DATA_DIR = Path(r"D:\4ICU\data_eicu")
PRETRAIN_DATA_PATH = DATA_DIR / "train"
FINETUNE_DATA_PATH = DATA_DIR / "val"

# 根目录
BASE_DIR = Path(__file__).parents[1]
# 存储路径
OUTPUT_DIR = BASE_DIR


# 自动创建目录（如果不存在）
for path in [OUTPUT_DIR]:
    path.mkdir(parents=True, exist_ok=True)
