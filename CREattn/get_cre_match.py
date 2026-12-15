# 元件和验证集K562有的元件相匹配

import glob
import pandas as pd
import os
import numpy as np
from intervaltree import Interval, IntervalTree

# 从bed文件中提取注释信息候选元件类型
def load_annotation_bed(bed_path, valid_chroms):
    annotation_dict = {}
    with open(bed_path) as f:
        for line in f:
            if line.startswith('#') or line.strip() == "":
                continue
            parts = line.strip().split('\t')
            chrom = parts[0]
            if chrom not in valid_chroms:
                continue
            start = int(parts[1])
            end = int(parts[2])
            label = parts[9]
            annotation_dict[(chrom, start, end)] = label
    return annotation_dict

def annotate_rows(df, annotation_dict, chrom_col='chrom', start_col='start', end_col='end'):
    annotations = []
    for idx, row in df.iterrows():
        key = (row[chrom_col], int(row[start_col]), int(row[end_col]))
        ann = annotation_dict.get(key, "Unannotated")
        annotations.append(ann)
    return annotations
# 合并调控元件和注意力分数,并添加候选元件类型
def merge_attention_to_elements(attn_csv, cre_csv, output_csv, annotation_dict):
    attn_df = pd.read_csv(attn_csv)
    cre_df = pd.read_csv(cre_csv)
    print(attn_df.columns)

    attn_df['gene_id'] = attn_df['sample_key'].str.extract(r'(ENSG\d+\.\d+)')

    attn_df['top_E_pos'] = attn_df['top_E_pos'].astype(str).str.split(',')
    attn_df['attn_score'] = attn_df['attn_score'].astype(str).str.split(',')
    attn_df['distance_to_g'] = attn_df['distance_to_g'].astype(str).str.split(',')
    attn_df['normalized_attn_score'] = attn_df['normalized_attn_score'].astype(str).str.split(',')
    score_columns = ['top_E_pos', 'attn_score', 'distance_to_g', 'normalized_attn_score']
    if 'rcs_zscore' in attn_df.columns:
        attn_df['rcs_zscore'] = attn_df['rcs_zscore'].astype(str).str.split(',')
        score_columns.append('rcs_zscore')

    attn_expanded = attn_df.explode(score_columns)
    attn_expanded['top_E_pos'] = attn_expanded['top_E_pos'].astype(int)
    attn_expanded['attn_score'] = attn_expanded['attn_score'].astype(float)
    attn_expanded['distance_to_g'] = attn_expanded['distance_to_g'].astype(int)
    attn_expanded['normalized_attn_score'] = attn_expanded['normalized_attn_score'].astype(float)
    if 'rcs_zscore' in attn_expanded.columns:
        attn_expanded['rcs_zscore'] = attn_expanded['rcs_zscore'].astype(float)

    # 构建掩码
    valid_mask = attn_expanded['top_E_pos'] != 0
    attn_expanded = attn_expanded[valid_mask]

    attn_expanded.rename(columns={'top_E_pos': 'start'}, inplace=True)

    print(f"cre_df：{len(cre_df)}")
    print(f"attn_expanded：{len(attn_expanded)}")

    merged_df = pd.merge(
        cre_df,
        attn_expanded[['gene_id', 'start', 'attn_score', 'distance_to_g', 'G_pos',
                       'normalized_attn_score'] + (['rcs_zscore'] if 'rcs_zscore' in attn_expanded.columns else [])],
        on=['gene_id', 'start'],
        how='inner'
    )

    # 添加注释
    merged_df['annotation'] = annotate_rows(merged_df, annotation_dict)
    merged_df['gene_id_base'] = merged_df['gene_id'].str.split('.').str[0]

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    merged_df.to_csv(output_csv, index=False)
    print(f"添加分数和注释完成：{output_csv}")

    return merged_df

# 主处理函数：指定细胞系和染色体
def process_cell_line(cell_line, chrom_list, base_root):
    cre_base_dir = f"./inputs/output/{cell_line}/up_down_CRE/all_0703"
    attn_base_dir = f"{base_root}/attn_result/pretrain/concat_32_global_add_hic/ONLY_K562_with_norm"
    output_dir = f"{base_root}/cre_with_score/ONLY_K562_with_norm"
    bed_path = f"./inputs/output/{cell_line}/{cell_line}_DNA.bed"

    os.makedirs(output_dir, exist_ok=True)

    annotation_dict = load_annotation_bed(bed_path, chrom_list)

    # 用于收集所有染色体的处理结果
    all_results = []

    for chrom in chrom_list:
        print(f"正在处理:{cell_line}-{chrom}")
        attn_csv = os.path.join(attn_base_dir, 'attention_results.csv')
        cre_csv = os.path.join(cre_base_dir, f"{chrom}_up_down_cCRE.csv")
        output_csv = os.path.join(output_dir, f"{chrom}_processed_with_scores.csv")

        if os.path.exists(attn_csv) and os.path.exists(cre_csv):
            merge_attention_to_elements(attn_csv, cre_csv, output_csv, annotation_dict)

            df_chrom = pd.read_csv(output_csv)
            all_results.append(df_chrom)

        else:
            if not os.path.exists(attn_csv):
                print(f"[缺少文件]  attention_results.csv: {attn_csv}")
            if not os.path.exists(cre_csv):
                print(f"[缺少文件]  cCRE.csv: {cre_csv}")
            print(f"缺少文件，跳过：{chrom}")

    # 合并所有染色体结果
    if all_results:
        merged_df = pd.concat(all_results, ignore_index=True)
        merged_csv_path = os.path.join(output_dir, "all_chromosomes_with_scores.csv")
        merged_df.to_csv(merged_csv_path, index=False)
        print(f"\n 所有染色体已合并保存为：{merged_csv_path}")
    else:
        print("\n 未找到任何染色体结果可合并。")

    return merged_df

def match_with_interval_tree(cre_df, enhancer_df):
    # 构建区间树，按 (染色体, 基因ID) 组织
    tree_dict = {}
    for _, enh_row in enhancer_df.iterrows():
        key = (enh_row['chr'], enh_row['gene_id'])
        if key not in tree_dict:
            tree_dict[key] = IntervalTree()
        tree_dict[key].add(Interval(enh_row['start'], enh_row['end'], enh_row))

    results = []

    for _, cre_row in cre_df.iterrows():
        key = (cre_row['chrom'], cre_row['gene_id_base'])
        tree = tree_dict.get(key, None)
        if not tree:
            continue

        for iv in tree.overlap(cre_row['start'], cre_row['end']):
            enh_row = iv.data
            overlap_start = max(cre_row['start'], enh_row['start'])
            overlap_end = min(cre_row['end'], enh_row['end'])
            overlap_len = overlap_end - overlap_start
            enhancer_len = enh_row['end'] - enh_row['start']
            overlap_ratio = overlap_len / enhancer_len if enhancer_len > 0 else 0

            combined = pd.concat([
                cre_row.drop(labels=['gene_id_base']),
                enh_row.add_suffix('_enhancer_df'),
                pd.Series({
                    'overlap_start': overlap_start,
                    'overlap_end': overlap_end,
                    'overlap_len': overlap_len,
                    'overlap_ratio': round(overlap_ratio, 4)
                })
            ])
            results.append(combined)

        # 若没有任何重叠，则不保留该 cre_row

    if results:
        merged_df = pd.DataFrame(results)
        merged_df.to_csv("./work/output/cre_with_score/ONLY_K562_with_norm/CRE-enhancer_with_norm.csv", index=False)
        print(f"[✓] 匹配并合并成功，共保留 {len(merged_df)} 个具有重叠的CRE-enhancer对。")
    else:
        merged_df = pd.DataFrame()
        print("[!] 没有找到任何重叠区域。")

    return merged_df



if __name__ == "__main__":
    base_root = './work/output'
    enhancer_path = "./inputs/output/K562/enhancer_gene_K562.csv"
    enhancer_df = pd.read_csv(enhancer_path)
    enhancer_df = enhancer_df.loc[:, ~enhancer_df.columns.str.contains('^Unnamed')]
    enhancer_df = enhancer_df[enhancer_df['ele_len'] > 0 ]


    cell_lines = ['K562']
    target_chroms = ['chr1', 'chr2','chr3','chr4','chr5','chr6','chr7','chr8','chr9','chr10',
              'chr11','chr12','chr13','chr14','chr15','chr16','chr17','chr18','chr19','chr20',
              'chr21','chr22',]

    for cell_line in cell_lines:
        print(f"开始处理细胞系：{cell_line}")
        process_cell_line(cell_line, target_chroms, base_root)
        cre_path = "./work/output/cre_with_score/ONLY_K562_with_norm/all_chromosomes_with_scores.csv"
        cre_df = pd.read_csv(cre_path)

        print(enhancer_df.columns)
        print(cre_df.columns)
        match_with_interval_tree(cre_df, enhancer_df)
        print("已经完成")
