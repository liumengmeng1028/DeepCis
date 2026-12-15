import os.path

import pandas as pd
import re

def extract_tf_list_from_csv(csv_file):
    df = pd.read_csv(csv_file)

    if 'Experiment targets' not in df.columns:
        raise ValueError("输入文件未检测到 'Experiment targets' 列")

    # 为每个细胞系提取 TF 名单
    tf_dict = {}

    for index, row in df.iterrows():
        biosample = row['Biosample term name']
        targets = row['Experiment targets'].split(',')
        # 去掉 '-human' 后缀，并去除空值
        cleaned_targets = [target.replace('-human', '') for target in targets if target.strip()]
        tf_dict[biosample] = cleaned_targets

    return tf_dict

def filter_meme_file(meme_file, tf_set, output_file):
    keep = False
    motif_block = []
    kept_count = 0
    total_count = 0

    with open(meme_file, 'r') as f_in, open(output_file, 'w') as f_out:
        # 保留前9行头部信息
        header_lines = []
        for _ in range(9):
            line = f_in.readline()
            header_lines.append(line)
        for l in header_lines:
            f_out.write(l)

        for line in f_in:
            if line.startswith('MOTIF'):
                # 遇到新 MOTIF，先写出上一个块（如果需要）
                if motif_block and keep:
                    for l in motif_block:
                        f_out.write(l)

                total_count += 1
                parts = line.strip().split()
                if len(parts) >= 3:
                    motif_name = parts[2]
                else:
                    motif_name = parts[1]
                keep = motif_name in tf_set
                if keep:
                    kept_count += 1

                motif_block = [line]
            else:
                motif_block.append(line)
                # 如果遇到空行，说明该块结束
                if line.strip() == '':
                    if keep:
                        for l in motif_block:
                            f_out.write(l)
                    motif_block = []
                    keep = False

        # 文件结束时检查最后一块是否需要写出
        if motif_block and keep:
            if motif_block[-1].strip() != '':
                motif_block.append('\n')
            for l in motif_block:
                f_out.write(l)
    print(f"[✓] 筛选完成：")
    print(f"    原 motif 数量: {total_count}")
    print(f"    筛选保留: {kept_count}")
    print(f"    已输出至: {output_file}")

if __name__ =='__main__':
    csv_file = "./tracks/DATA/final_unique_target.csv"
    meme_input_path = "./tracks/output/download_database/JASPAR2024_CORE_non-redundant_pfms_meme/merged_motifs.meme"
    # 从 CSV 文件提取 TF 列表
    tf_dict = extract_tf_list_from_csv(csv_file)
    print(tf_dict)

    # 为每个细胞系生成并筛选 MEME 文件
    for biosample, tf_list in tf_dict.items():
        print(f"正在处理细胞系: {biosample}")
        meme_output_dir = f"./tracks/output/analyze/{biosample}/"
        if not os.path.exists(meme_output_dir):
            os.makedirs(meme_output_dir, exist_ok=True)
        meme_output_path = os.path.join(meme_output_dir, f"{biosample}_filtered_merged_motifs.meme")
        filter_meme_file(meme_input_path, set(tf_list), meme_output_path)
        print(f"{biosample}处理后的已保存到{meme_output_path}")
