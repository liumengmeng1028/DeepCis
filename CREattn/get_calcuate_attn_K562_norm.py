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
import torch.nn.functional as F

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

log_file = './work/logs/get_K562_attention_score.log'
os.makedirs(os.path.dirname(log_file), exist_ok=True)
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
            model_output = model(inputs)
            outputs = model_output['tpm']
            # encoder2 returns pre-softmax attention logits for every layer.
            attn = model_output['attn'][-1]  # 获取最后一层的注意力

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

def analyze_attention(attentions, keys, E_pos_all, G_pos_all, E_mask_all, method="mean", CRE_N=180):
    """Extract gene-query -> cCRE-key scores from final-layer attention logits.

    ``attentions`` contains pre-softmax logits.
    Raw RCS (``attn_score``) is the head-averaged pre-softmax logit across all
    attention heads. Normalized RCS (``normalized_attn_score``) applies a
    within-gene softmax over all valid cCREs.
    """
    if method != "mean":
        raise ValueError("RCS requires mean aggregation across attention heads")

    results = []
    for key, attn, sample_E_pos, sample_G_pos, sample_E_mask in zip(
        keys, attentions, E_pos_all, G_pos_all, E_mask_all
    ):
        gene_pos = int(np.squeeze(sample_G_pos))
        valid_idx = np.flatnonzero(np.asarray(sample_E_mask, dtype=bool))
        if valid_idx.size == 0:
            continue

        # Shape: [heads, query, key]. Last query is the target gene;
        # preceding keys are cCREs. Returned values are pre-softmax logits.
        cre_logits = np.asarray(attn)[:, -1, :-1][:, valid_idx]

        # Step 1: Head-averaged pre-softmax logits (RCS_raw)
        mean_logit = cre_logits.mean(axis=0)

        # Step 2: Within-gene softmax over all valid cCREs (RCS_norm)
        shifted = mean_logit - mean_logit.max()
        exp_scores = np.exp(shifted)
        normalized_scores = exp_scores / exp_scores.sum()

        order = np.argsort(normalized_scores)[::-1][: min(CRE_N, valid_idx.size)]
        selected_idx = valid_idx[order]
        element_pos = np.asarray(sample_E_pos)[selected_idx]

        results.append({
            "key": key,
            "G_pos": gene_pos,
            "E_pos": element_pos.tolist(),
            "scores": mean_logit[order].tolist(),
            "normalized_scores": normalized_scores[order].tolist(),
            "distances": np.abs(element_pos - gene_pos).tolist(),
        })
    return results

def save_results(results, save_dir=None):
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, "attention_results.csv")

    df = pd.DataFrame([
        {
            "sample_key": r["key"],
            "G_pos": r["G_pos"],
            "top_E_pos": ",".join(map(str, r["E_pos"])),
            "attn_score": ",".join(map(lambda x: f"{x:.6f}", r["scores"])),
            "normalized_attn_score": ",".join(map(lambda x: f"{x:.8f}", r["normalized_scores"])),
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
    WEIGHTS = "./work/checkpoints/best_model_concat_32_global_add_hic_pretrain.pth"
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
    results = analyze_attention(attentions, keys, E_pos_all, G_pos_all, E_mask_all, method="mean", CRE_N=180)
    result_dir = "./work/output/attn_result/pretrain/concat_32_global_add_hic/ONLY_K562_with_norm/"
    save_results(results, save_dir=result_dir)




