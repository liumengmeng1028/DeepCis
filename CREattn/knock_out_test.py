import torch
from torch.utils.data import Dataset, DataLoader,get_worker_info
import numpy as np
from tqdm import tqdm
from concat_model.model_concat_32_global_add_hic import Model
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast, GradScaler
import logging
import os
from datetime import datetime
import glob
import re
from collections import defaultdict
from scipy.stats import pearsonr, spearmanr
import h5py
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import numpy as np
from collections import defaultdict

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# device = 'cpu'

def extract_knockout_position(csv_path, knock_type="top", percent=0.1):
    assert knock_type in ["top", "bottom"], "knock_type 必须是 'top' 或 'bottom'"
    if percent <= 0:
        return None
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"错误: 找不到 attention_results.csv 文件，请确保路径正确。")
        return defaultdict(list)

    knockout_dict = defaultdict(list)

    for idx, row in df.iterrows():
        key = str(row['sample_key']) # 确保 key 是字符串
        e_pos_list = list(map(int, str(row['top_E_pos']).split(','))) # 确保处理字符串
        scores_list = list(map(float, str(row['attn_score']).split(','))) # 确保处理字符串

        # 排除 E_pos=0 的位置
        valid = [(p, s) for p, s in zip(e_pos_list, scores_list) if p != 0]
        if len(valid) == 0:
            continue

        valid_sorted = sorted(valid, key=lambda x: x[1], reverse=True)
        n_select = max(1, int(len(valid_sorted) * percent))

        if knock_type == "top":
            selected_positions = [p for p, s in valid_sorted[:n_select]]
        else:  # bottom
            selected_positions = [p for p, s in valid_sorted[-n_select:]]

        knockout_dict[key] = selected_positions

    print(f"[Knockout Info] 提取了 {len(knockout_dict)} 个样本的 {knock_type}{int(percent * 100)}% knockout 元件列表")
    return knockout_dict



# 数据加载函数
class GenomeDataset(Dataset):
    def __init__(self, merged_hdf5_path, zero_cols=None, knockout_dict=None):
        self.hdf5_path = merged_hdf5_path
        self.zero_cols = zero_cols
        self.knockout_dict = knockout_dict
        self.file_handle = None

        # 加载所有 key（group 名），如 GM12878_ENSG00000111111
        with h5py.File(self.hdf5_path, 'r') as f:
            self.keys = list(f.keys())

    def __len__(self):
        return len(self.keys)

    def _get_file_handle(self):
        if self.file_handle is None:
            worker_info = get_worker_info()
            if worker_info is None:
                self.file_handle = h5py.File(self.hdf5_path, 'r')
            else:
                # 多进程下独立打开
                self.file_handle = h5py.File(self.hdf5_path, 'r', swmr=True)
        return self.file_handle

    def __getitem__(self, idx):
        f = self._get_file_handle()
        key = self.keys[idx]

        group = f[key]
        data_dict = {k: np.array(group[k]) for k in group.keys()}

        e_feature = np.nan_to_num(data_dict['E_feature'], nan=0.0)
        e_mask = data_dict['E_mask'].astype(bool)
        e_pos = data_dict['E_pos']

        if self.knockout_dict is not None:
            gene_id = key.split('_')[-1]
            knockout_positions = self.knockout_dict.get(gene_id, [])
            if knockout_positions:
                knockout_indices = np.isin(e_pos, knockout_positions)
                e_mask[knockout_indices] = False

        return {
            'E_base': torch.from_numpy(data_dict['E_base']).long(),
            'E_feature': torch.from_numpy(e_feature).float(),
            'E_hic': torch.from_numpy(data_dict['E_hic']).float(),
            'E_pos': torch.from_numpy(e_pos).long(),
            'G_pos': torch.from_numpy(data_dict['G_pos']).long().squeeze(),
            'G_gpos': torch.from_numpy(data_dict['G_gpos']).long().unsqueeze(0),
            'tpm': torch.from_numpy(np.log1p(data_dict['tpm'])).float().squeeze(),
            'E_mask': torch.from_numpy(e_mask).bool(),
        }

# 获取数据加载器
def get_data_loader(merged_h5_path, batch_size=4, shuffle=True, drop_last=True, knockout_dict=None):
    dataset = GenomeDataset(merged_h5_path, zero_cols=None, knockout_dict=knockout_dict)
    print(f"Dataset length: {len(dataset)}")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True,
        drop_last=False
    )

def evaluate(model, data_loader, device):
    model.eval()
    all_targets = []
    all_outputs = []

    total_batches = len(data_loader)
    print(f"开始评估，总批次数量：{total_batches}", flush=True)

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            # 进度显示（当前批次/总批次）
            progress = f"{batch_idx + 1}/{total_batches}"
            print(f"正在处理批次 {progress}...", flush=True)

            inputs ={
                k: v.to(device) for k, v in batch.items() if k != 'tpm'
            }
            targets = batch['tpm'].to(device)

            outputs = model(inputs)["tpm"]

            all_targets.extend(targets.cpu().numpy().ravel())  # 展平处理
            all_outputs.extend(outputs.cpu().numpy().ravel())
    # 转换为numpy数组
    targets_array = np.asarray(all_targets, dtype=np.float32)
    outputs_array = np.asarray(all_outputs, dtype=np.float32)

    # 初始化指标字典
    metrics = {}
    # 计算相关系数（带鲁棒性处理）
    try:
        metrics['pearson'], _ = pearsonr(targets_array, outputs_array)
    except ValueError:  # 捕获空数组等可能引发的错误
        metrics['pearson'] = np.nan

    # 计算斯皮尔曼相关系数（单调性）
    try:
        metrics['spearman'], _ = spearmanr(targets_array, outputs_array)
    except ValueError:
        metrics['spearman'] = np.nan

    # 均方误差（MSE）
    metrics['mse'] = mean_squared_error(targets_array, outputs_array)

    # 均方根误差（RMSE）
    metrics['rmse'] = np.sqrt(metrics['mse'])

    # 平均绝对误差（MAE）
    metrics['mae'] = mean_absolute_error(targets_array, outputs_array)

    # 决定系数（R²）
    try:
        metrics['r2'] = r2_score(targets_array, outputs_array)
    except ValueError:
        metrics['r2'] = np.nan

    # 对称平均绝对百分比误差（SMAPE）
    epsilon = 1e-8  # 防止除零
    metrics['smape'] = 100 * np.mean(
        2 * np.abs(outputs_array - targets_array) /
        (np.abs(targets_array) + np.abs(outputs_array) + epsilon)
    )

    return targets_array, outputs_array, metrics


def load_weights(model, weight_path):
    # 加载完整的状态字典
    state_dict = torch.load(weight_path, map_location=device)

    # 方案1：去除所有module.前缀（适用于单卡加载多卡保存的权重）
    new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

    # 加载调整后的权重
    missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)

    # 打印调试信息
    print("缺失的键:", missing_keys)
    print("意外的键:", unexpected_keys)

    return model

# 设备配置
model =Model().to(device)

cell_lines = ["GM12878", "K562", "HepG2", "HeLaS3", "HCT116"]
knock_strategies = [("top", 0), ("top", 0.05), ("top", 0.1), ("top", 0.15), ("top", 0.2), ("top", 0.25), ("top", 0.3),
                    ("bottom", 0.05), ("bottom", 0.1), ("bottom", 0.15), ("bottom", 0.2), ("bottom", 0.25), ("bottom", 0.3)]

WEIGHTS = "/data1/lixr/model_result_new/pretrain_0707/best_model_concat_32_global_add_hic_pretrain_20250709_093017.pth"
model = load_weights(model, WEIGHTS)
print(f"Loaded weights into model.")

# 存储所有细胞系的metrics
all_metrics_records = []

for cell in cell_lines:
    print(f"\n正在处理细胞系：{cell}")

    test_dir = f'/data1/lixr/output/{cell}/sample/sample_overall_32_16_0703'
    h5_files = sorted([
        os.path.join(test_dir, f)
        for f in os.listdir(test_dir)
        if f.startswith("chr") and f.endswith("_log_norm.h5")
    ])

    # 为每个细胞系创建输出目录
    cell_output_dir = f"/data1/lixr/output/analyze/{cell}"
    os.makedirs(cell_output_dir, exist_ok=True)

    # 处理每个染色体
    for h5_path in h5_files:
        chr_name = os.path.basename(h5_path).split("_")[0]
        print(f"\n--- 正在处理 {cell} - {chr_name} ---")

        # 获取真实TPM值以及相应的基因信息
        true_tpm = []
        chr_names = []
        gene_ids = []

        try:
            with h5py.File(h5_path, 'r') as f:
                for key in f.keys():
                    if 'tpm' in f[key]:
                        # 从key中提取染色体名和基因ID
                        # key格式应该是: {cell}_{gene_id} 或类似格式
                        parts = key.split('_')
                        if len(parts) >= 2:
                            gene_id = parts[-1]  # 最后一部分是基因ID
                        else:
                            gene_id = key

                        tpm_value = np.array(f[key]['tpm'])
                        tpm_log = np.log1p(tpm_value).ravel()

                        # 为每个TPM值添加对应的染色体名和基因ID
                        for _ in range(len(tpm_log)):
                            chr_names.append(chr_name)
                            gene_ids.append(gene_id)

                        true_tpm.extend(tpm_log)

            true_tpm = np.asarray(true_tpm, dtype=np.float32)
            print(f"加载了 {len(true_tpm)} 个真实TPM值")
        except Exception as e:
            print(f"加载真实TPM时出错: {e}")
            continue

        # 创建染色体预测结果DataFrame
        chr_results = pd.DataFrame({
            "chromosome": chr_names,
            "gene_id": gene_ids,
            "true_tpm": true_tpm
        })

        # 处理每种敲除策略
        for knock_type, knock_percent in knock_strategies:
            strategy_name = f"{knock_type}_{int(knock_percent * 100)}percent"
            print(f"  评估策略: {strategy_name}")

            # 获取敲除位置（0% 对照时不传入 knockout_dict，确保真正未遮蔽基线）
            if knock_percent == 0:
                knockout_dict = None
            else:
                csv_path = f"/data1/lixr/output/attn_result/pretrain/concat_32_global_add_hic/{cell}/{chr_name}_log_norm_with_norm/attention_results.csv"
                knockout_dict = extract_knockout_position(
                    csv_path=csv_path,
                    knock_type=knock_type,
                    percent=knock_percent
                )

            # 获取预测结果
            test_loader = get_data_loader(h5_path, batch_size=32, shuffle=False, knockout_dict=knockout_dict)
            targets, outputs, metrics = evaluate(model, test_loader, device=device)

            # 保存预测值到DataFrame
            chr_results[f"pred_{strategy_name}"] = outputs

            # 记录metrics
            metric_record = {
                'cell_line': cell,
                'chromosome': chr_name,
                'knock_type': knock_type,
                'knock_percent': knock_percent,
                'strategy': strategy_name,
                **metrics
            }
            all_metrics_records.append(metric_record)

        # 保存染色体结果
        chr_csv_path = os.path.join(cell_output_dir, f"{cell}_{chr_name}_predictions.csv")
        chr_results.to_csv(chr_csv_path, index=False)
        print(f"  已保存预测结果到: {chr_csv_path}")

print("\n保存所有metrics...")
# 保存所有metrics到一个文件
all_metrics_df = pd.DataFrame(all_metrics_records)
metrics_output_path = "/data1/lixr/output/analyze/all_evaluation_metrics.csv"
all_metrics_df.to_csv(metrics_output_path, index=False)
print(f"已保存所有metrics到: {metrics_output_path}")
