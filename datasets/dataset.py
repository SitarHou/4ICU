import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Iterator, Optional
import pickle
from pathlib import Path
from collections import defaultdict
import numpy as np
import math
from torch.utils.data import Sampler
import random
from collections import OrderedDict

class Creat_View:
    def __init__(self, min_events = 5, max_drop_ratio = 0.8, min_drop_ratio = 0.2, mask_ratio = 0.1, p_signal_mask_value = 0.9):
        self.min_events = min_events
        self.max_drop_ratio =  max_drop_ratio
        self.min_drop_ratio = min_drop_ratio
        self.mask_ratio = mask_ratio
        self.p_signal_mask_value = p_signal_mask_value

    def add_eos(self, values, times, var_ids, pad_mask, field_mask = None):
        bs, seq_len,_ = values.size()
        device = values.device
        eos_id = 51
        eos_values = torch.zeros(bs, 1, 1, device=device, dtype=values.dtype)
        eos_times = torch.full((bs, 1), 1439+0.1, device=device, dtype=times.dtype)
        eos_var_ids = torch.full((bs, 1), eos_id, device=device, dtype=var_ids.dtype)
        eos_pad_mask = torch.ones(bs, 1, device=device, dtype=pad_mask.dtype)
        values = torch.cat([values, eos_values], dim=1)
        times = torch.cat([times, eos_times], dim=1)
        var_ids = torch.cat([var_ids, eos_var_ids], dim=1)
        pad_mask = torch.cat([pad_mask, eos_pad_mask], dim=1)

        if field_mask is None:
            field_mask = torch.zeros_like(pad_mask, dtype=torch.long, device=device)
        else:
            eos_field = torch.zeros(bs, 1, device=device, dtype=field_mask.dtype)
            field_mask = torch.cat([field_mask, eos_field], dim=1)

        return values, times, var_ids, pad_mask, field_mask

    def build_mod3_view(self, values, times, ids, pad_mask, assign_ratio=0.1):
        """
        mod 3 split:
        - i % 3 == 1 -> view A
        - i % 3 == 0 -> view B
        - i % 3 == 2 -> randomly assigned to A or B
        """

        bs, max_len = pad_mask.shape
        device = values.device

        A_values = torch.zeros_like(values)
        A_times = torch.zeros_like(times)
        A_ids = torch.zeros_like(ids)
        A_pad = torch.zeros_like(pad_mask)

        B_values = torch.zeros_like(values)
        B_times = torch.zeros_like(times)
        B_ids = torch.zeros_like(ids)
        B_pad = torch.zeros_like(pad_mask)

        for b in range(bs):
            valid_len = int(pad_mask[b].sum().item())
            if valid_len <= 1:
                continue

            idx_A = []
            idx_B = []
            idx_rand = []

            for i in range(valid_len):
                if i % 3 == 1:
                    idx_A.append(i)
                elif i % 3 == 0:
                    idx_B.append(i)
                else:  # i % 3 == 2
                    idx_rand.append(i)

            # 随机把 mod==2 的 index 分配到 A 或 B
            random.shuffle(idx_rand)
            k = int(len(idx_rand) * assign_ratio)

            idx_A.extend(idx_rand[:k])
            idx_B.extend(idx_rand[k:])

            idx_A.sort()
            idx_B.sort()

            # 填充 view A
            LA = len(idx_A)
            if LA > 0:
                A_values[b, :LA] = values[b, idx_A]
                A_times[b, :LA] = times[b, idx_A]
                A_ids[b, :LA] = ids[b, idx_A]
                A_pad[b, :LA] = 1

            # 填充 view B
            LB = len(idx_B)
            if LB > 0:
                B_values[b, :LB] = values[b, idx_B]
                B_times[b, :LB] = times[b, idx_B]
                B_ids[b, :LB] = ids[b, idx_B]
                B_pad[b, :LB] = 1

        # EOS
        A_values, A_times, A_ids, A_pad, A_field = \
            self.add_eos(A_values, A_times, A_ids, A_pad)

        B_values, B_times, B_ids, B_pad, B_field = \
            self.add_eos(B_values, B_times, B_ids, B_pad)

        return (
            A_values, A_times, A_ids, A_pad, A_field,
            B_values, B_times, B_ids, B_pad, B_field
        )

    def build_odd_even_view(self, values, times, ids, pad_mask, swap_ratio=0.2):
        bs, max_len = pad_mask.shape
        device = values.device

        odd_values = torch.zeros_like(values)
        odd_times = torch.zeros_like(times)
        odd_ids = torch.zeros_like(ids)
        odd_pad = torch.zeros_like(pad_mask)

        even_values = torch.zeros_like(values)
        even_times = torch.zeros_like(times)
        even_ids = torch.zeros_like(ids)
        even_pad = torch.zeros_like(pad_mask)

        for b in range(bs):
            valid_len = int(pad_mask[b].sum().item())
            if valid_len <= 1:
                continue

            odd_idx = list(range(1, valid_len, 2))
            even_idx = list(range(0, valid_len, 2))

            max_swap = int(min(len(odd_idx), len(even_idx)) * swap_ratio)

            if max_swap > 0:
                swap_k = random.randint(0, max_swap)

                odd_swap = random.sample(odd_idx, swap_k)
                even_swap = random.sample(even_idx, swap_k)

                odd_idx = list(set(odd_idx) - set(odd_swap))
                even_idx.extend(odd_swap)

                even_idx = list(set(even_idx) - set(even_swap))
                odd_idx.extend(even_swap)

            odd_idx.sort()
            even_idx.sort()

            L_odd = len(odd_idx)
            if L_odd > 0:
                odd_values[b, :L_odd] = values[b, odd_idx]
                odd_times[b, :L_odd] = times[b, odd_idx]
                odd_ids[b, :L_odd] = ids[b, odd_idx]
                odd_pad[b, :L_odd] = 1

            L_even = len(even_idx)
            if L_even > 0:
                even_values[b, :L_even] = values[b, even_idx]
                even_times[b, :L_even] = times[b, even_idx]
                even_ids[b, :L_even] = ids[b, even_idx]
                even_pad[b, :L_even] = 1

        odd_values, odd_times, odd_ids, odd_pad, odd_field = \
            self.add_eos(odd_values, odd_times, odd_ids, odd_pad)

        even_values, even_times, even_ids, even_pad, even_field = \
            self.add_eos(even_values, even_times, even_ids, even_pad)

        return (
            odd_values, odd_times, odd_ids, odd_pad, odd_field,
            even_values, even_times, even_ids, even_pad, even_field
        )

    def build_subsequence_view(self, values, times, ids, pad_mask):
        bs, max_len = pad_mask.shape

        out_values = torch.zeros_like(values)
        out_times = torch.zeros_like(times)
        out_ids = torch.zeros_like(ids)
        out_pad = torch.zeros_like(pad_mask)

        for b in range(bs):
            valid_len = int(pad_mask[b].sum().item())

            L = random.randint(self.min_events, valid_len)
            start = random.randint(0, valid_len - L)

            out_values[b, :L] = values[b, start:start + L]
            out_times[b, :L] = times[b, start:start + L]
            out_ids[b, :L] = ids[b, start:start + L]
            out_pad[b, :L] = 1

        out_values, out_times, out_ids, out_pad, out_field = self.add_eos(values, times, ids, pad_mask)
        return out_values, out_times, out_ids, out_pad, out_field

    def build_drop_view(self, values, times, ids, pad_mask):
        bs, max_len = pad_mask.shape

        out_values = torch.zeros_like(values)
        out_times = torch.zeros_like(times)
        out_ids = torch.zeros_like(ids)
        out_pad = torch.zeros_like(pad_mask)

        for b in range(bs):
            valid_len = int(pad_mask[b].sum().item())
            min_drop = int(valid_len * self.min_drop_ratio)
            max_drop = int(valid_len * self.max_drop_ratio)

            drop_len = random.randint(min_drop, max_drop)

            start = random.randint(1, valid_len - drop_len)

            keep = list(range(0, start)) + list(range(start + drop_len, valid_len))
            L = len(keep)

            out_values[b, :L] = values[b, keep]
            out_times[b, :L] = times[b, keep]
            out_ids[b, :L] = ids[b, keep]
            out_pad[b, :L] = 1

        out_values, out_times, out_ids, out_pad, out_field = self.add_eos(values, times, ids, pad_mask)
        return out_values, out_times, out_ids, out_pad, out_field

    def build_mask_view_4test(self, values, times, ids, pad_mask):
        MASK_VALUE = 1

        device = values.device
        bs, max_len = pad_mask.shape

        values_m = values.clone()
        ids_m = ids.clone()
        field_mask = torch.zeros_like(ids, dtype=torch.long)

        # -------- valid positions (exclude padding & BOS) --------
        valid_mask = pad_mask.bool()
        valid_mask[:, 0] = False  # 不 mask 第一个 token（BOS）

        # -------- signal
        signal_mask = (ids < 7) & valid_mask
        signal_mask  = signal_mask.unsqueeze(-1)
        rand_value = torch.rand_like(values)
        mask_value = (rand_value < 0.05) & signal_mask

        values_m[mask_value] = 0.0
        field_mask[mask_value.squeeze(-1)] = MASK_VALUE

        out_values, out_times, out_ids, out_pad, out_field = \
            self.add_eos(values_m, times, ids_m, pad_mask, field_mask)

        return out_values, out_times, out_ids, out_pad, out_field

    def build_mask_view_fast(self, values, times, ids, pad_mask):
        unk_id = 52
        MASK_VALUE = 1
        MASK_VAR = 2

        device = values.device
        bs, max_len = pad_mask.shape

        values_m = values.clone()
        ids_m = ids.clone()
        field_mask = torch.zeros_like(ids, dtype=torch.long)

        # -------- valid positions (exclude padding & BOS) --------
        valid_mask = pad_mask.bool()
        valid_mask[:, 0] = False  # 不 mask 第一个 token（BOS）

        # -------- signal / non-signal --------
        signal_mask = (ids < 7) & valid_mask
        nonsignal_mask = (ids >= 7) & valid_mask

        # -------- event mask: 30% --------
        rand_event = torch.rand_like(ids.float())

        mask_signal_event = (rand_event < 0.30) & signal_mask
        mask_nonsignal_event = (rand_event < 0.30) & nonsignal_mask
        mask_event = mask_signal_event | mask_nonsignal_event

        ids_m[mask_event] = unk_id
        field_mask[mask_event] = MASK_VAR

        # -------- value mask: remaining signal, 5% --------
        remaining_signal = signal_mask & (~mask_signal_event)
        remaining_signal = remaining_signal.unsqueeze(-1)
        rand_value = torch.rand_like(values)
        mask_value = (rand_value < 0.05) & remaining_signal

        values_m[mask_value] = 0.0
        field_mask[mask_value.squeeze(-1)] = MASK_VALUE

        out_values, out_times, out_ids, out_pad, out_field = \
            self.add_eos(values_m, times, ids_m, pad_mask, field_mask)

        return out_values, out_times, out_ids, out_pad, out_field


    def build_mask_view(self, values, times, ids, pad_mask):
        unk_id = 52
        MASK_VALUE = 1
        MASK_VAR = 2

        bs, max_len = pad_mask.shape
        device = values.device

        values_m = values.clone()
        ids_m = ids.clone()

        # 0: no mask, 1: mask value, 2: mask var_id
        field_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)

        for b in range(bs):
            valid_len = int(pad_mask[b].sum().item())
            if valid_len == 0:
                continue

            # -------- Step 1: collect indices --------
            idx_signal = []
            idx_nonsignal = []

            for i in range(1, valid_len):
                if ids[b, i].item() < 7:
                    idx_signal.append(i)
                else:
                    idx_nonsignal.append(i)

            # -------- Step 2: event mask (30%) --------
            num_mask_signal = int(len(idx_signal) * 0.30)
            num_mask_nonsignal = int(len(idx_nonsignal) * 0.30)

            mask_signal_event = (
                random.sample(idx_signal, num_mask_signal)
                if num_mask_signal > 0 else []
            )
            mask_nonsignal_event = (
                random.sample(idx_nonsignal, num_mask_nonsignal)
                if num_mask_nonsignal > 0 else []
            )

            event_mask_set = set(mask_signal_event + mask_nonsignal_event)

            for i in event_mask_set:
                ids_m[b, i] = unk_id
                field_mask[b, i] = MASK_VAR

            remaining_signal = list(set(idx_signal) - set(mask_signal_event))
            num_value_mask = int(len(remaining_signal) * 0.05)

            if num_value_mask > 0:
                value_mask_idx = random.sample(remaining_signal, num_value_mask)
                for i in value_mask_idx:
                    values_m[b, i] = 0.0
                    field_mask[b, i] = MASK_VALUE

        out_values, out_times, out_ids, out_pad, out_field = \
            self.add_eos(values_m, times, ids_m, pad_mask, field_mask)

        return out_values, out_times, out_ids, out_pad, out_field

    def build_event_mask_indices(self, pad_mask, mask_ratio=0.1, mode="train"):
        """
        pad_mask: [B, T], 1 表示一个真实 event
        return: BoolTensor [B, T], True 表示该 event 被 mask
        """
        B, T = pad_mask.shape
        device = pad_mask.device

        mask_indices = torch.zeros((B, T), dtype=torch.bool, device=device)

        for b in range(B):
            event_idx = torch.where(pad_mask[b] == 1)[0]
            N = len(event_idx)
            if N == 0:
                continue

            M = max(1, int(round(N * mask_ratio)))  # 10% event

            if mode == "train":
                selected = event_idx[
                    torch.randperm(N, device=device)[:M]
                ]
            else:
                # 测试 / 验证：永远 mask 同样的 event
                selected = event_idx[:M]

            mask_indices[b, selected] = True

        return mask_indices

    def train_mask(self, values, pad_mask, mode):
        """
        mask_indices: True = 这个 event 被 mask，用于插值监督
        """
        MASK_VALUE = 1
        mask_indices = self.build_event_mask_indices(pad_mask,mode=mode)
        values_m = values.clone()
        field_mask = torch.zeros_like(pad_mask, dtype=torch.long)

        values_m[mask_indices] = 0.0  # mask value
        field_mask[mask_indices] = MASK_VALUE  # 插值监督标记

        return values_m, field_mask


class dataset(Dataset):
    """
    标签：
    - Patch级别: 每个patch一个标签
    - Patient级别: 同一患者的所有patches共享标签
    """

    def __init__(
            self,
            data_dir: str,
            cache_size: int = 50,
            lab_keys = None,
            task = None
    ):
        """
        Args:
            data_dir: 患者数据目录
            cache_size: 缓存大小
        """
        self.data_dir = Path(data_dir)
        # 构建索引
        self.patient_files = sorted(self.data_dir.glob("*.pkl"))
        self.index = []

        self.cache = OrderedDict()
        self.cache_size = cache_size


        #构建带标签数据集索引
        for patient_file in self.patient_files:
            patient_id = patient_file.stem

            # 加载patches获取数量
            with open(patient_file, 'rb') as f:
                patient_data = pickle.load(f)

            if task is not None:
                if task !='phenotype':
                    patient_label = patient_data.get(task , None)
                    patient_label = np.asarray(patient_label)
                    if patient_label ==-1:
                        continue
                else:
                    phenotype = patient_data.get('phenotype', None)
                    phenotype = np.asarray(phenotype)
                    if np.all(phenotype == -1):
                        continue
            if isinstance(patient_data, dict):
                s_values = patient_data.get('s_value', None)
                self.include_static = True
            else:
                s_values = None
                self.include_static = False

            if s_values is not None :
                self.static_dim = s_values.shape[0]
            else:
                self.static_dim = 1
            self.index.append((patient_file, patient_id))

            self.LABEL_KEYS = lab_keys


    def _load_patient_data(self, patient_id: str):
        """加载患者数据（带缓存）"""
        if patient_id in self.cache:
            self.cache.move_to_end(patient_id)
            return self.cache[patient_id]

        patient_file = self.data_dir / f"{patient_id}.pkl"
        with open(patient_file, 'rb') as f:
            patient_data = pickle.load(f)

        self.cache[patient_id] = patient_data
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)

        return  patient_data

    def __len__(self):
        return len(self.index)
    def __getitem__(self, idx):
        file_path, patient_id = self.index[idx]

        # 加载数据
        patch = self._load_patient_data(patient_id)

        item =  {
            'values': torch.FloatTensor(patch['values']),
            'ids': torch.LongTensor(patch['ids']),
            'times': torch.FloatTensor(patch['times']),
            'patient_id': patient_id
        }

        if self.include_static:
            s_values = patch.get('s_value', None)
            labels = {}
            for k in self.LABEL_KEYS:
                if k == 'phenotype':
                    labels[k] = torch.FloatTensor(patch[k])  # (25,)
                else:
                    labels[k] = torch.tensor(patch[k], dtype=torch.float32)
            if s_values is not None:
                item['s_values'] = torch.FloatTensor(s_values)
                item['labels'] = labels
            else:
                item['s_values'] = torch.zeros(self.static_dim if self.static_dim > 0 else 1)
                item['labels'] = labels
        return item


def collate_fn_with_labels(batch: List[Dict]) -> Dict:
    """处理带标签的batch"""
    B = len(batch)
    max_len = max(item['values'].shape[0] for item in batch)
    feature_dim = batch[0]['values'].shape[1]

    padded_values = torch.zeros(B, max_len, feature_dim)
    padded_ids = torch.zeros(B, max_len, dtype=torch.long)
    padded_times = torch.zeros(B, max_len)
    masks = torch.zeros(B, max_len, dtype=torch.bool)

    has_static = 's_values' in batch[0]


    if has_static:
        static_dim = batch[0]['s_values'].shape[0]
        s_values = torch.zeros(B,static_dim)

        labels = {}
        for k, v in batch[0]['labels'].items():
            if k == 'phenotype':
                labels[k] = torch.zeros(B, len(v), dtype=torch.float)  # (B, 25)
            else:
                labels[k] = torch.zeros(B, dtype=torch.float)
    for i, item in enumerate(batch):
        seq_len = item['values'].shape[0]
        padded_values[i, :seq_len] = item['values']
        padded_ids[i, :seq_len] = item['ids']
        padded_times[i, :seq_len] = item['times']
        masks[i, :seq_len] = True

        if has_static:
            s_values[i] = item['s_values']
            for k, v in item['labels'].items():
                if k == 'phenotype':
                    labels[k][i] = torch.as_tensor(v, dtype=torch.float)
                else:
                    labels[k][i] = float(v)

    result =  {
        'values': padded_values,
        'ids': padded_ids,
        'times': padded_times,
        'masks': masks,
        'patient_id': [item['patient_id'] for item in batch]
    }

    if has_static:
        result['s_values'] = s_values
        result['labels'] = labels

    return result


def get_patient(
        data_dir: str):
    data_path = Path(data_dir)
    patients = [f.stem for f in data_path.glob("*.pkl")]

    return patients


class LengthBasedBatchSampler(Sampler):
    """
    基于序列长度的batch采样器

    特点：
    - 将样本按长度分桶
    - 同一batch内的样本来自同一桶或相邻桶
    - 大幅减少padding，提升训练效率
    """

    def __init__(
            self,
            dataset,
            batch_size: int,
            bucket_boundaries: Optional[List[int]] = None,
            drop_last: bool = False,
            shuffle: bool = True,
            seed: int = 42,
            indices: Optional[List[int]] = None,
    ):
        """
        Args:
            dataset: 数据集（需要能访问序列长度）
            batch_size: batch大小
            bucket_boundaries: 桶边界 [10, 20, 30, 40, 50]
                - 生成桶: [0-10), [10-20), [20-30), [30-40), [40-50), [50-inf)
            drop_last: 是否丢弃不完整的batch
            shuffle: 是否打乱
            seed: 随机种子
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.seed = seed

        if indices is None:
            self.indices = list(range(len(dataset)))
        else:
            self.indices = list(indices)

        # 默认桶边界
        if bucket_boundaries is None:
            bucket_boundaries = [10, 20, 30, 40, 50, 60, 70, 80]
        self.bucket_boundaries = sorted(bucket_boundaries)

        # 构建索引
        self._build_buckets()

    def _build_buckets(self):
        """构建长度桶"""
        print("构建长度桶...")

        # 获取所有样本的长度
        self.lengths = []
        for idx in self.indices:
            try:
                item = self.dataset[idx]
                if 'values' in item:
                    length = item['values'].shape[0]
                elif 'ids' in item:
                    length = item['ids'].shape[0]
                else:
                    length = len(item)
                self.lengths.append(length)

            except Exception as e:
                print(f"警告: 无法获取样本{idx}的长度，使用默认值50")
                self.lengths.append(50)

        self.lengths = np.array(self.lengths)

        # 分配到桶
        self.buckets = defaultdict(list)

        for idx, length in enumerate(self.lengths):
            bucket_idx = self._get_bucket_idx(length)
            self.buckets[bucket_idx].append(idx)

        # 统计信息
        print(f"总样本数: {len(self.dataset)}")
        print(f"桶数量: {len(self.buckets)}")
        print(f"长度统计: min={self.lengths.min()}, max={self.lengths.max()}, "
              f"mean={self.lengths.mean():.1f}, std={self.lengths.std():.1f}")

        print("\n桶分布:")
        for bucket_idx in sorted(self.buckets.keys()):
            count = len(self.buckets[bucket_idx])
            if bucket_idx < len(self.bucket_boundaries):
                lower = self.bucket_boundaries[bucket_idx - 1] if bucket_idx > 0 else 0
                upper = self.bucket_boundaries[bucket_idx]
                range_str = f"[{lower}, {upper})"
            else:
                lower = self.bucket_boundaries[-1]
                range_str = f"[{lower}, ∞)"

            print(f"  桶{bucket_idx} {range_str}: {count} 样本")

    def _get_bucket_idx(self, length: int) -> int:
        """获取长度对应的桶索引"""
        for idx, boundary in enumerate(self.bucket_boundaries):
            if length < boundary:
                return idx
        return len(self.bucket_boundaries)  # 最后一个桶

    def __iter__(self) -> Iterator[List[int]]:
        """生成batch"""
        # 设置随机种子（用于每个epoch）
        if self.shuffle:
            np.random.seed(self.seed + self.epoch if hasattr(self, 'epoch') else self.seed)

        # 从每个桶生成batches
        all_batches = []

        for bucket_idx in sorted(self.buckets.keys()):
            indices = self.buckets[bucket_idx].copy()

            # 打乱桶内样本
            if self.shuffle:
                np.random.shuffle(indices)

            # 生成batches
            for i in range(0, len(indices), self.batch_size):
                batch = indices[i:i + self.batch_size]

                if len(batch) < self.batch_size and self.drop_last:
                    continue

                all_batches.append(batch)
            if len(all_batches) > 1:
                new_batches = []
                i = 0

                while i < len(all_batches):
                    batch = all_batches[i]

                    if len(batch) == 1:
                        if i == 0:
                            all_batches[i + 1] = batch + all_batches[i + 1]
                        else:
                            new_batches[-1].extend(batch)
                        i += 1
                    else:
                        new_batches.append(batch)
                        i += 1

                all_batches = new_batches
        # 打乱batch顺序
        if self.shuffle:
            np.random.shuffle(all_batches)

        for batch in all_batches:
            yield batch

    def __len__(self) -> int:
        """返回batch数量"""
        total = 0
        for bucket_idx in self.buckets:
            n = len(self.buckets[bucket_idx])
            if self.drop_last:
                total += n // self.batch_size
            else:
                total += (n + self.batch_size - 1) // self.batch_size
        return total

    def set_epoch(self, epoch: int):
        """设置epoch（用于分布式训练）"""
        self.epoch = epoch


def sample_indices_by_ratio(indices, ratio, seed=42):
    if ratio == 1.0:
        return indices
    if ratio == 0.0:
        return []

    rng = np.random.default_rng(seed)
    n = int(len(indices) * ratio)
    return rng.choice(indices, size=n, replace=False).tolist()


def get_loader(data_dir, cache_size, batch_size, bucket_boundaries=[100, 200, 300, 400], shuffle=True, lab_keys=None, ratio=None, seed=None,task=None):
    train_dataset = dataset(
        data_dir=data_dir / 'train',
        cache_size=cache_size,
        lab_keys=lab_keys,
        task = task
    )
    val_dataset = dataset(
        data_dir=data_dir / 'val',
        cache_size=cache_size,
        lab_keys=lab_keys,
        task = task
    )
    test_dataset = dataset(
        data_dir=data_dir / 'test',
        cache_size=cache_size,
        lab_keys=lab_keys,
        task = task
    )
    temp_dataset = dataset(
        data_dir=data_dir / 'external',
        cache_size=cache_size,
        lab_keys=lab_keys,
        task = task
    )

    train_sampler = LengthBasedBatchSampler(
        train_dataset,
        batch_size=batch_size,
        bucket_boundaries=bucket_boundaries,
        shuffle=shuffle,
    )
    val_sampler = LengthBasedBatchSampler(
        val_dataset,
        batch_size=batch_size,
        bucket_boundaries=bucket_boundaries,
        shuffle=shuffle
    )
    test_sampler = LengthBasedBatchSampler(
        test_dataset,
        batch_size=batch_size,
        bucket_boundaries=bucket_boundaries,
        shuffle=shuffle
    )
    temp_sampler = LengthBasedBatchSampler(
        temp_dataset,
        batch_size=batch_size,
        bucket_boundaries=bucket_boundaries,
        shuffle=shuffle
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=collate_fn_with_labels,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        collate_fn=collate_fn_with_labels,
        num_workers=0
    )
    test_loader = DataLoader(
        test_dataset,
        batch_sampler=test_sampler,
        collate_fn=collate_fn_with_labels,
        num_workers=0
    )
    temp_loader = DataLoader(
        temp_dataset,
        batch_sampler=temp_sampler,
        collate_fn=collate_fn_with_labels,
        num_workers=0
    )
    return train_loader, val_loader, test_loader, temp_loader
