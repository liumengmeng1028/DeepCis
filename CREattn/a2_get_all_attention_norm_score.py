# 计算所有元件的得分
import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info
import numpy as np
from concat_model.model_concat_32_global_add_hic import Model
import matplotlib.pyplot as plt
import os
from scipy.stats import pearsonr, spearmanr
import h5py
import pandas as pd
import seaborn as sns
import glob
import torch.nn.functional as F

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class GenomeDataset(Dataset):
    def __init__(self, merged_hdf5_path, target_keys=None, zero_cols=None):
        self.hdf5_path = merged_hdf5_path
        self.target_keys = target_keys
        self.zero_cols = zero_cols
        self.file_handle = None

        with h5py.File(self.hdf5_path, 'r') as f:
            all_keys = list(f.keys())
            # print("all_keys:", all_keys)

            if self.target_keys is not None:
                target_gene_ids = set(self.target_keys)
                # print("target_gene_ids:", target_gene_ids)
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
            attn = model(inputs)['attn'][-1]  # 获取最后一层的注意力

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
    results = []
    for idx, (key, attn, sample_E_pos, sample_G_pos, sample_E_mask) in enumerate(zip(keys, attentions, E_pos_all, G_pos_all, E_mask_all)):

        sample_G_pos = np.squeeze(sample_G_pos)  # 去掉多余的维度，保证sample_G_pos是一个整数
        # 聚合注意力头
        if method == "mean":
            attn_mean = np.mean(attn, axis=0)
        elif method == "max":
            attn_mean = np.max(attn, axis=0)
        else:
            raise ValueError(f"不支持的聚合方法：{method}")
        # 获取基因节点对 CRE 的注意力（最后一行，去掉最后一个元素）
        last_row = attn_mean[-1, :-1]

        mask = sample_E_mask.astype(bool)  # 去掉 gene，保留前 CRE_N 位掩码
        print(f"Mask shape: {mask.shape}")

        # 1. 提取有效位置的 logits
        valid_scores = last_row[mask]
        # 2. softmax归一化有效值
        exp_scores = np.exp(valid_scores - np.max(valid_scores))
        normalized_valid_scores = exp_scores / np.sum(exp_scores)
        # 3. 创建归一化 attention 向量（被 mask 的位置设为 0）
        normalized_full = np.zeros_like(last_row)
        normalized_full[mask] = normalized_valid_scores

        # 获取CRE_N CRE索引及分数
        sorted_indices = np.argsort(last_row)[::-1][:CRE_N]
        sorted_scores = last_row[sorted_indices]
        # 获取CRE_N CRE的基因组位置（E_pos）
        top_E_pos = sample_E_pos[sorted_indices]
        distances = np.abs(top_E_pos - sample_G_pos)

        # 5. 同样位置提取归一化分数
        sorted_scores_norm = normalized_full[sorted_indices]

        results.append({
            "key":key,
            "G_pos":int(sample_G_pos),
            "E_pos": top_E_pos.tolist(),
            "scores": sorted_scores.tolist(),
            "distances": distances.tolist(),
            "normalized_scores": sorted_scores_norm.tolist()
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
            "attn_score":",".join(map(lambda x: f"{x:.6f}",r["scores"])),
            "normalized_attn_score": ",".join(map(lambda x: f"{x:.6f}", r["normalized_scores"])),
            "distance_to_g": ",".join(map(str, r["distances"]))
        }
        for r in results
    ])
    df.to_csv(csv_path, index=False)
    print(f"结果已保存至{csv_path}")
    return csv_path

def save_cre_attention_to_csv(attn, E_pos, mask=None, save_dir=None, key='sample'):
    os.makedirs(save_dir, exist_ok=True)

    attn_mean = np.mean(attn,axis=0)

    # 去掉最后一个gene节点对应的行和列
    attn_cre_only = attn_mean[:-1, :-1]

    E_pos_cre = E_pos
    if mask is not None:
        mask_cre = mask.astype(bool)
        # 只保留掩码为True的调控元件
        attn_cre_only = attn_cre_only[np.ix_(mask_cre, mask_cre)]
        E_pos_cre = E_pos_cre[mask_cre]

        def rowwise_softmax(x):
            e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
            return e_x / e_x.sum(axis=1, keepdims=True)

        attn_norm_cre_only = rowwise_softmax(attn_cre_only)


    attn_df = pd.DataFrame(attn_cre_only, index=E_pos_cre, columns=E_pos_cre)
    attn_csv_path = os.path.join(save_dir, f"{key}_cre_attention.csv")
    attn_df.to_csv(attn_csv_path)
    print(f"Saved original CRE attention matrix for {key} at {attn_csv_path}")

    attn_norm_df = pd.DataFrame(attn_norm_cre_only, index=E_pos_cre, columns=E_pos_cre)
    attn_norm_csv_path = os.path.join(save_dir, f"{key}_cre_normalized_attention.csv")
    attn_norm_df.to_csv(attn_norm_csv_path)
    print(f"Saved normalized CRE attention matrix for {key} at {attn_norm_csv_path}")


if __name__ == "__main__":

    model = Model().to(device)
    WEIGHTS = "./work/checkpoints/best_model_concat_32_global_add_hic_pretrain.pth"
    model = load_weights(model, WEIGHTS)
    model.eval()
    print("Loaded weights into model.")

    cell_lines = ["GM12878", "K562", "HepG2", "HeLaS3", "HCT116"]
    base_input_dir = "./work/output"
    for cell_line in cell_lines:
        input_dir = os.path.join(base_input_dir, cell_line, "sample", "sample_overall_32_16_0703")
        hdf5_files = sorted(glob.glob(os.path.join(input_dir, "*.h5")))
        print(f"[Main]细胞系{cell_line}发现HDF5文件数：{len(hdf5_files)}")

        for file_path in hdf5_files:
            file_name = os.path.splitext(os.path.basename(file_path))[0]
            print(f"\n===== 处理细胞系: {cell_line} | 文件: {file_name} =====")

            test_loader = get_data_loader(file_path, target_keys=None, batch_size=32, shuffle=False)

            attentions, keys, E_pos_all, G_pos_all, E_mask_all = evaluate(model, test_loader, device=device)
            # 提取注意力
            results = analyze_attention(attentions, keys, E_pos_all, G_pos_all, E_mask_all, method="mean", CRE_N=180)
            result_dir = f"./work/output/attn_result/pretrain/concat_32_global_add_hic/{cell_line}/{file_name}_with_norm/"
            os.makedirs(result_dir, exist_ok=True)
            save_results(results, save_dir=result_dir)

            for i, key in enumerate(keys):
                attn = attentions[i]

                save_cre_attention_to_csv(
                    attn=attn,
                    E_pos=E_pos_all[i],
                    mask=E_mask_all[i],
                    save_dir=f'./work/output/attn_result/pretrain/concat_32_global_add_hic/{cell_line}/{file_name}_with_norm/cre_attn_csvs',
                    key=key
                )
            print(f"\n{file_name}处理完成")
