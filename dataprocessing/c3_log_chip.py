# 对表观组特征进行log（1+x）归一化
import glob
import pandas as pd
import numpy as np
import os

def feature_normalize(input_dir, output_dir, file_pattern, dataset_name, normalize=True):

    files = glob.glob(os.path.join(input_dir, file_pattern))
    if not files:
        print(f"No matching files found in {input_dir}")
        return

        # 读取并合并所有文件
    df_list = []
    for file in files:
        df = pd.read_csv(file)
        df_list.append(df)

    merged_df = pd.concat(df_list, ignore_index=True)  # 叠加所有数据，并忽略索引

    if normalize:
        # 删除指定列
        columns_to_drop = ["ATAC_signal"]
        merged_df = merged_df.drop(columns=columns_to_drop, errors="ignore")
        features = merged_df.columns[4:]  # 假设要归一化的列是从第5列开始
        # 使用 log(1 + x) 进行变换
        merged_df[features] = np.log1p(merged_df[features])  # log(1+x) 变换

        # merged_df[features] = (merged_df[features] - merged_df[features].min()) / (merged_df[features].max() - merged_df[features].min())

    os.makedirs(output_dir, exist_ok=True)
    # output_file = os.path.join(output_dir, f"merged_{dataset_name}_normalized.csv")
    # merged_df.to_csv(output_file, index=False)

    print(f"Merged and normalized data saved to: {output_file}")

    return merged_df


output_dir = "./inputs/output/Panc1/feature_normalized/log_chip"
chip_input_dir = "./inputs/output/Panc1/merged/"

# 进行 log(1+x) 归一化
chip_df = feature_normalize(chip_input_dir, output_dir, file_pattern="merged_chr*_signals.csv", dataset_name="chip")
chip_df.to_csv("./inputs/output/Panc1/feature_normalized/log_chip/all_chip_features_normalized.csv", index=False)

grouped = chip_df.groupby("chrom")
for chrom, group in grouped:
    print(f"Processing {chrom}...")
    output_file = f"./inputs/output/Panc1/feature_normalized/log_chip/{chrom}_chip_features_normalized.csv"
    group.to_csv(output_file, index=False)
    print(f"{chrom} feature file saved to {output_file}")
