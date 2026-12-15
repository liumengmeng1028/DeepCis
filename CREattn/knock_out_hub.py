import torch
from torch.utils.data import Dataset, DataLoader,get_worker_info
import numpy as np
from tqdm import tqdm
from concat_model.model_concat_no_hic import Model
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

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
# device = 'cpu'


# 数据加载函数
class GenomeDataset(Dataset):
    def __init__(self, merged_hdf5_path, zero_cols=None, knockout_positions=None, target_genes=None):
        self.hdf5_path = merged_hdf5_path
        self.zero_cols = zero_cols
        self.knockout_positions = knockout_positions if knockout_positions is not None else []
        self.file_handle = None

        # 加载所有 key（group 名），如 GM12878_ENSG00000111111
        with h5py.File(self.hdf5_path, 'r') as f:
            all_keys = list(f.keys())
            print(all_keys)

        if target_genes is not None:
            # 过滤 keys，只保留包含目标基因ID的样本
            self.keys = [k for k in all_keys if any(gene in k for gene in target_genes)]
        else:
            self.keys = all_keys
        print(f"[Dataset] 总样本数: {len(all_keys)}, 目标基因样本数: {len(self.keys)}")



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

        if self.knockout_positions:
            # 找出e_pos中属于knockout_positions的位置索引，掩码掉
            knockout_indices = np.isin(e_pos, self.knockout_positions)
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
def get_data_loader(merged_h5_path, batch_size=4, shuffle=True, drop_last=True, knockout_positions=None, target_genes=None):
    dataset = GenomeDataset(merged_h5_path, zero_cols=None, knockout_positions=knockout_positions, target_genes=target_genes)
    print(f"Dataset length: {len(dataset)}")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True,
        drop_last=False
    )

def evaluate(model, data_loader, device, save_pred_csv_path=None):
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

    if save_pred_csv_path is not None:
        pred_df = pd.DataFrame({
            "true_tpm_log1p": targets_array,
            "pred_tpm_log1p": outputs_array
        })
        pred_df.to_csv(save_pred_csv_path, index=False)
        print(f"[Info] 已保存预测与真实 TPM 到 {save_pred_csv_path}")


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

# 设备配置
model =Model().to(device)
WEIGHTS = "./work/model_result_new/pretrain/best_model_concat_no_hic_pretrain_20250623_074123.pth"
model = load_weights(model, WEIGHTS)

print(f"Loaded weights into model.")

test_dir = './inputs/output/GM12878/sample/sample_overall_32_16_new/'
# 扫描所有chr开头的h5文件
h5_files = sorted([
    os.path.join(test_dir, f)
    for f in os.listdir(test_dir)
    if f.startswith("chr") and f.endswith("_log_norm.h5")
])
print(f"检测到{len(h5_files)}个染色体文件。开始评估...\n")

# 记录失败的染色体
failed_chr = []
target_chrs = {"chr1"}

# 手动指定要knockout的元件位置列表（不用从csv提取）
knockout_positions = ['27873383', '111620296', '203342446', '161068792', '204516998', '150567335', '41268121', '1065371', '37859024', '111200101', '32292149', '161069279', '16351938', '27602278', '159013555', '161726906', '41661676', '15975601', '44819368', '15975358', '19597348', '155167904', '202184706', '27872727', '159010106', '19597149', '205592215', '221741838', '204516554', '44740060', '181034614', '44740297', '37859292', '38815039', '204507758', '32292335', '16367686', '44731257', '16367871', '110873348', '37595630', '109640261', '16351552', '1038756', '1064651', '181092931', '8859353', '153922615', '153922412', '41662119', '16367479', '23743686', '153670566', '161068302', '155934135', '39105943', '37481100', '160608012', '1063578', '44819572', '203273652', '27489863', '2546584', '151399649', '39105490', '41661316', '27874110', '39105161', '27873070', '44730755']
# knockout_positions = None
target_genes = None

for h5_path in h5_files:
    chr_name = os.path.basename(h5_path).split("_")[0]
    if chr_name not in target_chrs:
        continue  # 跳过不在目标列表中的染色体
    print(f"\n--- 正在评估{chr_name} ---")

    try:
        test_loader = get_data_loader(h5_path, batch_size=32, shuffle=False, knockout_positions=knockout_positions, target_genes=target_genes)
        save_dir = "./inputs/output/GM12878/analyze/knockout/pred_vs_true_hub/"
        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)

        save_pred_csv_path = os.path.join(save_dir, f"{chr_name}_pred_vs_true_hub.csv")

        metrics = evaluate(model, test_loader, device=device, save_pred_csv_path=save_pred_csv_path)
        print(f"Evaluation Metrics (Model: {os.path.basename(WEIGHTS)}, Test Set: {h5_path}):")
        for name, value in metrics.items():
            print(f"{name.upper():<10}: {value:.4f}")
    except Exception as e:
        print(f"[ERROR] 在评估{chr_name}时发生错误:{e}")
        failed_chr.append(chr_name)
