# 计算所有元件的得分
import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info
import numpy as np
from concat_model.model_concat_32_global_add_hic import Model
import matplotlib.pyplot as plt
import os
from scipy.stats import pearsonr, spearmanr
import h5py
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import seaborn as sns
import logging
import os

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

log_file = './work/test/get_K562_attention_score.log'
logging.basicConfig(level=logging.INFO,  # 设置日志级别为INFO
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.StreamHandler(),  # 输出到控制台
                              logging.FileHandler(log_file, mode='w')])  # 输出到日志文件

class GenomeDataset(Dataset):
    def __init__(self, merged_hdf5_path, target_keys=None, zero_cols=None):
        self.hdf5_path = merged_hdf5_path
        self.target_keys = target_keys
        self.zero_cols = zero_cols
        self.file_handle = None

        with h5py.File(self.hdf5_path, 'r') as f:
            all_keys = list(f.keys())
            print("all_keys:", all_keys)

            if self.target_keys is not None:
                target_gene_ids = set(self.target_keys)
                print("target_gene_ids:", target_gene_ids)
                self.keys = [
                    k for k in all_keys
                    if k.split('_')[-1].split('.')[0] in target_gene_ids
                ]
                print(f"[Debug] 示例 target_gene_ids: {list(target_gene_ids)[:5]}")
                print(f"[Debug] 示例 HDF5 keys: {all_keys[:5]}")
                print(f"[Debug] 过滤后匹配的 keys: {self.keys[:5]}")
                print(f"[Dataset] 原始样本数: {len(all_keys)}, 过滤后: {len(self.keys)}")
            else:
                self.keys = all_keys
                print(f"[Dataset] 加载全部样本: {len(self.keys)}")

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
            'key': key,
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
def get_data_loader(hdf5_path, target_keys=None, batch_size=16, shuffle=True):

    dataset = GenomeDataset(hdf5_path, target_keys, zero_cols=None)

    print(f"[DataLoader] 实际加载样本数: {len(dataset)}")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,  # 启用锁页内存加速数据到 GPU 的传输
    )
def load_weights(model, weight_path):
    state_dict = torch.load(weight_path, map_location=device)
    new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
    print("缺失的键：", missing_keys)
    print("意外的键：", unexpected_keys)
    return model

def evaluate(model, data_loader, device):
    model.eval()
    all_keys = []
    all_targets = []
    all_outputs = []
    all_attentions = []
    all_E_pos = []
    all_G_pos = []
    all_E_mask = []

    total_batches = len(data_loader)
    print(f"开始评估，总批次数量：{total_batches}", flush=True)

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            print(f"正在处理批次 {batch_idx + 1}/{total_batches}...", flush=True)

            batch_keys = batch['key']
            all_keys.extend(batch_keys)
            all_E_pos.append(batch['E_pos'].cpu().numpy())
            all_G_pos.append(batch['G_pos'].cpu().numpy())
            all_E_mask.append(batch['E_mask'].cpu().numpy())

            inputs = {
                k: v.to(device) for k, v in batch.items()
                if k != 'key' and torch.is_tensor(v)
            }
            targets = inputs['tpm']
            outputs = model(inputs)['tpm']
            attn = model(inputs)['attn'][-1]

            all_targets.extend(targets.cpu().numpy().ravel())
            all_outputs.extend(outputs.cpu().numpy().ravel())
            all_attentions.append(attn.cpu().numpy())
        # 拼接所有样本信息（list of batch → array of samples）
        E_pos_all = np.concatenate(all_E_pos, axis=0)  # [num_samples, seq_len]
        G_pos_all = np.concatenate(all_G_pos, axis=0)  # [num_samples, 1]
        E_mask_all = np.concatenate(all_E_mask, axis=0)  # [num_samples, seq_len]

        try:
            attentions = np.concatenate(all_attentions, axis=0)  # [num_samples, num_heads, seq_len, seq_len]
            print(f"合并后的注意力权重形状：{attentions.shape}")
        except ValueError as e:
            print(f"注意力合并失败：{str(e)}")
            attentions = None

        # 返回增加了 E_mask_all
        return attentions, all_keys, E_pos_all, G_pos_all, E_mask_all

def plot_attention_matrix(attention_matrix, key, save_dir=None,
                          show_plot=False, highlight_top_k=0, cmap='custom', figsize=(10, 8),
                          mask=None, dpi=300, **heatmap_kws):
    if len(attention_matrix.shape) != 2:
        raise ValueError("Attention matrix should be a 2D array")
    os.makedirs(save_dir, exist_ok=True)

    if cmap == 'custom':
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list(
            'custom_cmap',
            [
                '#003d74',  # 深邃蓝，
                '#158bb8',  # 柔和蓝，
                '#bcd4e7',  # 浅蓝，接近白色的蓝色
                '#ffffff',  # 白色
                '#ff8a80',  # 浅红，接近白色的红色
                '#d50021',  # 原来的红
                '#8b0000'  # 更深的红
            ],  # 蓝-白-红
            N=256
        )

    plt.figure(figsize=figsize)
    plt.title(f"{key} Attention Map", fontsize=12)
    attn_plot = attention_matrix.copy()
    if mask is not None:
        mask = mask.astype(bool)
        valid_indices = np.where(mask)[0]
        attn_plot = attn_plot[np.ix_(mask, mask)]  # 筛选注意力矩阵中有效的行和列
    else:
        valid_indices = np.arange(attention_matrix.shape[0])

    sns.heatmap(attn_plot, cmap=cmap, square=True,
                cbar_kws={"shrink": 0.8, "label": "Attention Weight"},
                xticklabels=False, yticklabels=False, **heatmap_kws)
    if highlight_top_k > 0:
        for row_idx, row in enumerate(attn_plot):
            top_indices = np.argpartition(row, -highlight_top_k)[-highlight_top_k:]
            for col_idx in top_indices:
                plt.scatter(col_idx + 0.5, row_idx + 0.5, s=3, color='red', alpha=1)

            # 加个简单图例
        plt.legend([plt.Line2D([0], [0], marker='o', color='w',
                               markerfacecolor='red', markersize=6)],
                   ['Top-k Attention'], loc='upper right')
    plt.tight_layout()
    save_path = os.path.join(save_dir, f"{key}_attention.png")
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    if show_plot:
        plt.show()
    else:
        plt.close()
def plot_last_row_attention(last_row, key, top_k=180, save_dir='gene_img', mask=None, highlight_n=10):
    last_row = np.array(last_row)
    length = len(last_row)

    # 应用掩码：只保留有效位置
    if mask is None:
        mask = np.ones(length, dtype=bool)
    else:
        mask = np.array(mask, dtype=bool)  # 显式转换为布尔数组

    valid_indices = np.arange(length)[mask]         # 有效位置的索引
    valid_scores = last_row[mask]                   # 有效位置的分数

    min_score = valid_scores.min()
    max_score = valid_scores.max()
    if max_score > min_score:
        norm_scores = (valid_scores - min_score) / (max_score - min_score)
    else:
        norm_scores = np.zeros_like(valid_scores)

    # 选出 top_k 中分数最高的位置（在有效位置中排序）
    sorted_idx = np.argsort(norm_scores)[::-1]  # [::-1意思是从小到大反转成从大到小]
    topk_indices = sorted_idx[:top_k]  # 注意：这里是 bar 的局部索引（不是全局位置）
    highlight_indices = sorted_idx[:highlight_n]
    plt.figure(figsize=(15, 5))

    # 画所有有效位置的柱子，默认浅色
    bars = plt.bar(valid_indices, norm_scores, color='skyblue', alpha=0.7)

    # 用不同颜色突出这几个柱子
    for idx in highlight_indices:
        bars[idx].set_color('crimson')
        bars[idx].set_alpha(1.0)

    plt.title(f"Attention Scores for Key: {key}\n(Red: Top-{highlight_n} Highlighted)", fontsize=12)
    plt.xlabel("Regulatory Element Index", fontsize=12)
    plt.ylabel("Normalized Attention Score", fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{key}_cre_attention.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def analyze_attention(attentions, keys, E_pos_all, G_pos_all, method="mean", CRE_N=180):
    results = []
    for idx, (key, attn) in enumerate(zip(keys, attentions)):
        sample_E_pos = E_pos_all[idx]
        sample_G_pos = np.squeeze(G_pos_all[idx])  # 去掉多余的维度，保证sample_G_pos是一个整数
        # 聚合注意力头
        if method == "mean":
            attn_mean = np.mean(attn, axis=0)
        elif method == "max":
            attn_mean = np.max(attn, axis=0)
        else:
            raise ValueError(f"不支持的聚合方法：{method}")
        # 获取基因节点对 CRE 的注意力（最后一行，去掉最后一个元素）
        last_row = attn_mean[-1, :-1]
        # 获取CRE_N CRE索引及分数
        sorted_indices = np.argsort(last_row)[::-1][:CRE_N]
        sorted_scores = last_row[sorted_indices]
        # 获取CRE_N CRE的基因组位置（E_pos）
        top_E_pos = sample_E_pos[sorted_indices]
        distances = np.abs(top_E_pos - sample_G_pos)

        results.append({
            "key":key,
            "G_pos":int(sample_G_pos),
            "E_pos": top_E_pos.tolist(),
            "scores": sorted_scores.tolist(),
            "distances": distances.tolist()
        })
    return results

def save_results(results, save_dir=None):
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, f"attention_results.csv")

    df =pd.DataFrame([
        {
            "sample_key": r["key"],
            "G_pos": r["G_pos"],
            "top_E_pos": ",".join(map(str, r["E_pos"])),
            "attn_score":",".join(map(lambda x: f"{x:.4f}",r["scores"])),
            "distance_to_g": ",".join(map(str, r["distances"]))
        }
        for r in results
    ])
    df.to_csv(csv_path, index=False)
    print(f"结果已保存至{csv_path}")
    return csv_path

if __name__ == "__main__":
    # 设备配置
    model = Model().to(device)
    WEIGHTS = "./work/model_result_new/pretrain_0707/best_model_concat_32_global_add_hic_pretrain_20250709_093017.pth"
    model = load_weights(model, WEIGHTS)
    print(f"Loaded weights into model.")

    # 加载数据
    enhancer_gene_path = "./inputs/output/K562/enhancer_gene_K562.csv"
    enhancer_gene_df = pd.read_csv(enhancer_gene_path)
    target_keys = enhancer_gene_df['gene_id'].drop_duplicates().tolist()
    print(f"[Main] 待分析基因数量: {len(target_keys)}")

    test_path = './work/output/K562/sample/sample_overall_32_16_0703/merged_K562_log_norm.h5'
    test_loader = get_data_loader(test_path, target_keys=target_keys, batch_size=32, shuffle=False)

    # 验证加载的 key 是否匹配
    sample = next(iter(test_loader))
    print("Loaded keys:", sample['key'])  # 应只包含 target_genes 对应的键

    attentions, keys, E_pos_all, G_pos_all, E_mask_all = evaluate(model, test_loader, device=device)

    # 分析注意力
    results = analyze_attention(attentions, keys, E_pos_all, G_pos_all, method="mean", CRE_N=180)
    result_dir = "./work/output/attn_result/pretrain/concat_32_global_add_hic/ONLY_K562/"
    save_results(results, save_dir=result_dir)

    for i, key in enumerate(keys):
        attn = attentions[i]  # [num_heads, seq_len, seq_len]
        attn_mean = attn.mean(axis=0)  # 聚合多个 head -> [seq_len, seq_len]

        # 去掉最后一行/列的 gene 节点
        attn_cre_only = attn_mean[:-1, :-1]
        mask = E_mask_all[i]  # shape: [seq_len]

        # === 可视化 Attention 矩阵
        plot_attention_matrix(
            attention_matrix=attn_cre_only,
            key=key,
            save_dir=os.path.join(result_dir, "figures"),
            show_plot=False,
            highlight_top_k=10,
            mask=mask  # 传入掩码
        )
        logging.info(f"{key} Attention矩阵可视化完成!")

        # === 可视化 Attention 的最后一行（Gene 节点对所有 CRE 的注意力）
        last_row = attn_mean[-1, :-1]  # gene 节点的注意力分布
        plot_last_row_attention(
            last_row=last_row,
            key=key,
            top_k=180,
            save_dir=os.path.join(result_dir, "figures"),
            mask=mask  # 传入掩码
        )
        print(f"{key} 最后一行可视化完成!")
