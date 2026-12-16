import tempfile
import os

# 设置临时目录为其他位置
tempfile.tempdir = '/data1/lixr/temp'
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader,get_worker_info
import numpy as np
from tqdm import tqdm
from concat_model.model_concat_32_global_add_hic import Model
import os
from scipy.stats import pearsonr, spearmanr
import h5py
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import random
from itertools import combinations
from torch import nn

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
                self.file_handle = h5py.File(self.hdf5_path, 'r')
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
def get_data_loader(merged_h5_path, batch_size=4, shuffle=True, drop_last=True, zero_cols=None):
    dataset = GenomeDataset(merged_h5_path, zero_cols=zero_cols)
    print(f"Dataset length: {len(dataset)}")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=8,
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
        for batch_idx, batch in enumerate(tqdm(data_loader, desc="Evaluating Batches", leave=False)):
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

def random_perturbation_and_evaluation(cell_line, chromosome, model, test_loader, device, num_iterations=10, min_cols=5, max_cols=13, results_list=None):

    if results_list is None:
        results_list = []

    # 对于每个失活列的数量（5-13），进行10次实验
    for num_zero_cols in range(min_cols, max_cols + 1):
        for iteration in range(num_iterations):
            # 随机选择指定数量的列来失效
            zero_cols = random.sample(range(test_loader.dataset[0]['E_feature'].shape[2]), num_zero_cols)
            print(f"{cell_line} = {chromosome} 第 {iteration+1} 次，失活列数为 {num_zero_cols} 的随机列：{zero_cols}")
            # 重新设置数据加载器，传入失活列
            test_loader = get_data_loader(merged_h5_path=test_loader.dataset.hdf5_path, batch_size=16,zero_cols=zero_cols)
            # 进行评估
            metrics = evaluate(model, test_loader, device)

            # 将每次实验的失活列和第几次失活加入结果
            metrics['cell_line'] = cell_line
            metrics['chrom'] = chromosome
            metrics['zero_cols'] = str(zero_cols)
            metrics['iteration'] = iteration + 1
            metrics['num_zero_cols'] = num_zero_cols
            metrics['mode'] = 'random'

            results_list.append(metrics)

    return results_list

def single_column_ablation_evaluation(cell_line, chromosome, model, test_loader, device, results_list=None):
    if results_list is None:
        results_list = []

    # 获取总特征列数
    feature_dim = test_loader.dataset[0]['E_feature'].shape[2]
    for col in range(feature_dim):
        print(f"{cell_line} = {chromosome} 正在依次失活第 {col} 列")
        test_loader_single = get_data_loader(
            merged_h5_path=test_loader.dataset.hdf5_path,
            batch_size=16,
            shuffle=False,
            zero_cols=[col]
        )
        metrics = evaluate(model, test_loader_single, device)
        metrics['cell_line'] = cell_line
        metrics['chrom'] = chromosome
        metrics['zero_cols'] = str([col])
        metrics['iteration'] = 0  # 表示非随机，单列失活
        metrics['num_zero_cols'] = 1
        metrics['mode'] = 'single_column'  # 标记模式

        results_list.append(metrics)

    return results_list

def exhaustive_feature_subset_search(cell_line, chromosome, model, test_loader, device,
                                     min_keep=2, max_keep=6, metric_key='pearson'):
    '''
    穷举所有可能的特征组合（从16列中取k列，k=2~6），
    并记录每种保留数量下最优组合的评估指标。
    '''
    total_features = test_loader.dataset[0]['E_feature'].shape[2]
    all_feature_indices = list(range(total_features))
    results = []

    for k in range(min_keep, max_keep + 1):
        print(f"\n>>> 正在评估保留 {k} 个特征的所有组合（共 {len(list(combinations(all_feature_indices, k)))} 种）")
        best_pearson = -float('inf')
        best_subset = None
        best_metrics = {}

        for combo in combinations(all_feature_indices, k):
            zero_cols = [i for i in all_feature_indices if i not in combo]
            temp_loader = get_data_loader(
                merged_h5_path=test_loader.dataset.hdf5_path,
                batch_size=32,
                shuffle=False,
                zero_cols=zero_cols
            )
            metrics = evaluate(model, temp_loader, device)
            pearson_score = metrics.get(metric_key, -np.inf)
            if np.isnan(pearson_score):
                pearson_score = -np.inf

            if pearson_score > best_pearson:
                best_pearson = pearson_score
                best_subset = combo
                best_metrics = metrics.copy()
        print(f"[k={k}] 最佳保留列: {best_subset} => {metric_key}: {best_pearson:.4f}")
        best_metrics.update({
            'cell_line': cell_line,
            'chrom': chromosome,
            'kept_cols': str(best_subset),
            'num_kept': k,
            'mode': 'exhaustive_search',
            'metric': metric_key,
            'pearson': best_pearson
        })
        results.append(best_metrics)

    return results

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
    model = nn.DataParallel(model)  # 使用 DataParallel 进行多卡支持
    model.to(device)  # 将模型移动到目标设备

    return model

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = "cpu"
    print(f"Using device: {device}")


    if torch.cuda.device_count() > 1:
        print(
            f"使用 {torch.cuda.device_count()} 张 GPU：{', '.join([f'cuda:{i}' for i in range(torch.cuda.device_count())])}")

    cell_line_test_dirs = {
        'HeLaS3': '/data1/lixr/output/sample_per_cell/HeLaS3/sample_overall_32_16_0703/',
        'HepG2': '/data1/lixr/output/sample_per_cell/HepG2/sample_overall_32_16_0703/',
        'GM12878': '/data1/lixr/output/sample_per_cell/GM12878/sample_overall_32_16_0703/',
        'K562': '/data1/lixr/output/sample_per_cell/K562/sample_overall_32_16_0703/',
        'HCT116': '/data1/lixr/output/sample_per_cell/HCT116/sample_overall_32_16_0703/',
        # 'HepG2': '/data1/lixr/output/sample_per_cell/HepG2/sample_overall_32_16_0703/',
        # 'HeLaS3': '/data1/lixr/output/sample_per_cell/HeLaS3/sample_overall_32_16_0703/',

    }
    cell_line_keep_values = {
        'HeLaS3': {'min_keep': 2, 'max_keep': 6},
        'HepG2': {'min_keep': 2, 'max_keep': 6},
        'GM12878': {'min_keep': 2, 'max_keep': 6},
        'K562': {'min_keep': 2, 'max_keep': 6},
        'HCT116': {'min_keep': 2, 'max_keep': 6},
    }
    failed_chr = []
    target_chrs = ["chr16"]
    # target_chrs = {"chr1", "chr2", "chr3", "chr4", "chr5", "chr6", "chr7", "chr8",
    #                "chr9", "chr10", "chr11", "chr12", "chr13", "chr14", "chr15", "chr16",
    #                "chr17", "chr18", "chr19", "chr20","chr21","chr22",}

    WEIGHTS = "/data1/lixr/model_result_new/pretrain_0707/best_model_concat_32_global_add_hic_pretrain_20250709_093017.pth"

    all_results = []

    for cell_line, test_dir_path in cell_line_test_dirs.items():
        print(f"\n======== 正在评估细胞系: {cell_line} ========")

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

        cell_line_results = []  # 存储当前细胞系的所有结果

        for h5_path in h5_files:
            chr_name = os.path.basename(h5_path).split("_")[0]
            if chr_name not in target_chrs:
                continue # 跳过不在目标列表中的染色体
            print(f"\n--- 正在评估 {cell_line} 的 {chr_name} ---")

            try:
                test_loader = get_data_loader(h5_path, batch_size=32, shuffle=False)
                metrics = evaluate(model, test_loader, device=device)
                min_keep = cell_line_keep_values.get(cell_line, {}).get('min_keep', 2)
                max_keep = cell_line_keep_values.get(cell_line, {}).get('max_keep', 6)

                # 执行贪心子集搜索
                exhaustive_results = exhaustive_feature_subset_search(
                    cell_line=cell_line,
                    chromosome=chr_name,
                    model=model,
                    test_loader=test_loader,
                    device=device,
                    min_keep=min_keep,
                    max_keep=max_keep,
                    metric_key='pearson'
                )
                cell_line_results.extend(exhaustive_results)

            except Exception as e:
                print(f"[ERROR] 在评估 {cell_line} 的 {chr_name} 时发生错误: {e}")
                continue
        # 将每个细胞系的结果保存到单独的文件
        cell_line_output_csv = f"/data1/lixr/output/analyze/random_perturbation_result/{cell_line}_exhaustive_results.csv"
        df_cell_line = pd.DataFrame(cell_line_results)
        df_cell_line.to_csv(cell_line_output_csv, index=False)
        print(f"\n{cell_line} 评估结果已保存到：{cell_line_output_csv}")
        # 将当前细胞系的结果添加到总结果中
        all_results.extend(cell_line_results)

    df_all = pd.DataFrame(all_results)
    output_csv = "/data1/lixr/output/analyze/random_perturbation_result/all_exhaustive_results.csv"
    df_all.to_csv(output_csv, index=False)
    print(f"\n 所有评估结果已保存到：{output_csv}")
