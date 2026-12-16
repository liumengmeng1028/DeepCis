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

# device = "cpu"
# 数据加载函数
class GenomeDataset(Dataset):
    def __init__(self, merged_hdf5_path, zero_cols=None):
        self.hdf5_path = merged_hdf5_path
        self.zero_cols = zero_cols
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
        if self.zero_cols is not None:
            for col in self.zero_cols:
                e_feature[:, :, col] = 0.0

        return {
            'E_base': torch.from_numpy(data_dict['E_base']).long(),
            'E_feature': torch.from_numpy(e_feature).float(),
            'E_hic': torch.from_numpy(data_dict['E_hic']).float(),
            'E_pos': torch.from_numpy(data_dict['E_pos']).long(),
            'G_pos': torch.from_numpy(data_dict['G_pos']).long().squeeze(),
            'G_gpos': torch.from_numpy(data_dict['G_gpos']).long().unsqueeze(0),
            'tpm': torch.from_numpy(np.log1p(data_dict['tpm'])).float().squeeze(),
            'E_mask': torch.from_numpy(data_dict['E_mask']).bool(),
        }

# 获取数据加载器
def get_data_loader(merged_h5_path, batch_size=4, shuffle=True, drop_last=True):
    dataset = GenomeDataset(merged_h5_path, zero_cols=None)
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
    except ValueError as e:
        metrics['pearson'] = np.nan

    # 计算斯皮尔曼相关系数（单调性）
    try:
        metrics['spearman'], _ = spearmanr(targets_array, outputs_array)
    except:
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
    except:
        metrics['r2'] = np.nan

    # 对称平均绝对百分比误差（SMAPE）
    epsilon = 1e-8  # 防止除零
    metrics['smape'] = 100 * np.mean(
        2 * np.abs(outputs_array - targets_array) /
        (np.abs(targets_array) + np.abs(outputs_array) + epsilon)
    )

    del all_targets, all_outputs

    return metrics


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

if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # device = "cpu"
    print(f"Using device: {device}")

    cell_line_test_dirs = {
        'GM12878': './work/output/GM12878/sample/sample_overall_32_16_0703/',
        'K562': './work/output/K562/sample/sample_overall_32_16_0703/',
        'HepG2': './work/output/HepG2/sample/sample_overall_32_16_0703/',
        'HeLaS3': './work/output/HeLaS3/sample/sample_overall_32_16_0703/',
        'HCT116': './work/output/HCT116/sample/sample_overall_32_16_0703/',
    }
    all_autosomes = {f"chr{i}" for i in range(1, 23)}
    cell_line_target_chrs = {
        'GM12878': {"chr6"},
        'K562': {"chr6"},
        'HepG2': {"chr6"},
        'HeLaS3': {"chr6"},
        'HCT116': all_autosomes,
    }
    failed_chr = []
    WEIGHTS = "./work/checkpoints/best_model_concat_32_global_add_hic_pretrain.pth"

    for cell_line, test_dir_path in cell_line_test_dirs.items():
        target_chrs = cell_line_target_chrs[cell_line]
        print(f"\n======== 正在评估细胞系: {cell_line} (目标染色体数: {len(target_chrs)}) ========")
        
        # 重新初始化模型并加载权重，确保每次评估都是从干净的模型开始
        model = Model().to(device)
        model = load_weights(model, WEIGHTS)
        print(f"Loaded weights into model for {cell_line} from {WEIGHTS}.")

        h5_files = sorted([
            os.path.join(test_dir_path, f)
            for f in os.listdir(test_dir_path)
            if f.startswith('chr') and f.endswith("_log_norm.h5")
        ])
        print(f"在 {cell_line} 目录中检测到 {len(h5_files)} 个染色体文件。")

        overall_metrics_per_cell_line = {
            'pearson': [], 'spearman': [], 'mse': [], 'rmse': [], 'mae': [], 'r2': [], 'smape': []
        }

        for h5_path in h5_files:
            chr_name = os.path.basename(h5_path).split("_")[0]
            if chr_name not in target_chrs:
                continue # 跳过不在目标列表中的染色体
            print(f"\n--- 正在评估 {cell_line} 的 {chr_name} ---")

            try:
                test_loader = get_data_loader(h5_path, batch_size=32, shuffle=False)
                metrics = evaluate(model, test_loader, device=device)
                print(f"Evaluation Metrics (Model: {os.path.basename(WEIGHTS)}, Test Set: {h5_path}):")
                for name, value in metrics.items():
                    print(f"{name.upper():<10}: {value:.4f}")
                    # 收集每个指标，用于计算平均值
                    overall_metrics_per_cell_line[name].append(value)
            except Exception as e:
                print(f"[ERROR] 在评估 {cell_line} 的 {chr_name} 时发生错误: {e}")
                failed_chr.append(f"{cell_line}_{chr_name}")

        print(f"\n--- {cell_line} 总结 ---")
        if overall_metrics_per_cell_line['pearson']:  # 检查是否有成功评估的染色体
            for name, values in overall_metrics_per_cell_line.items():
                # 过滤掉 NaN 值再计算平均，防止因为某些染色体评估失败导致平均值是NaN
                valid_values = [v for v in values if not np.isnan(v)]
                if valid_values:
                    print(f"Average {name.upper():<10}: {np.mean(valid_values):.4f}")
                else:
                    print(f"Average {name.upper():<10}: N/A (所有测试染色体评估失败或指标为NaN)")
        else:
            print(f"没有 {cell_line} 的染色体成功完成评估。")

        if failed_chr:
            print(f"以下染色体在 {cell_line} 中评估失败: {', '.join(failed_chr)}")

    print("\n======== 所有细胞系评估完成 ========")

