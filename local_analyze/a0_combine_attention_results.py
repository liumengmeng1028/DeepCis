import glob
import pandas as pd
import os
import numpy as np

# 从 GTF 中提取 gene_id 和 gene_name 的映射表
def parse_gtf_geneid_to_name(gtf_file):
    gene_map = {}
    with open(gtf_file, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            fields = line.strip().split('\t')
            if len(fields) < 9:
                continue
            attr = fields[8]
            if 'gene_id' in attr and 'gene_name' in attr:
                gene_id = attr.split('gene_id "')[1].split('"')[0]
                gene_name = attr.split('gene_name "')[1].split('"')[0]
                gene_map[gene_id] = gene_name
    return gene_map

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

    attn_df['gene_id'] = attn_df['sample_key'].str.extract(r'(ENSG\d+\.\d+)')

    attn_df['top_E_pos'] = attn_df['top_E_pos'].astype(str).str.split(',')
    attn_df['attn_score'] = attn_df['attn_score'].astype(str).str.split(',')
    attn_df['distance_to_g'] = attn_df['distance_to_g'].astype(str).str.split(',')
    attn_df['normalized_attn_score'] = attn_df['normalized_attn_score'].astype(str).str.split(',')

    attn_expanded = attn_df.explode(['top_E_pos', 'attn_score', 'distance_to_g', 'normalized_attn_score'])
    attn_expanded['top_E_pos'] = attn_expanded['top_E_pos'].astype(int)
    attn_expanded['attn_score'] = attn_expanded['attn_score'].astype(float)
    attn_expanded['distance_to_g'] = attn_expanded['distance_to_g'].astype(int)
    attn_expanded['normalized_attn_score'] = attn_expanded['normalized_attn_score'].astype(float)

    # 构建掩码
    valid_mask = attn_expanded['top_E_pos'] != 0
    attn_expanded = attn_expanded[valid_mask]

    attn_expanded.rename(columns={'top_E_pos': 'start'}, inplace=True)

    print(f"cre_df：{len(cre_df)}")
    print(f"attn_expanded：{len(attn_expanded)}")

    merged_df = pd.merge(
        cre_df,
        attn_expanded[['gene_id', 'start', 'attn_score', 'distance_to_g', 'G_pos', 'normalized_attn_score']],
        on=['gene_id', 'start'],
        how='inner'
    )

    # 添加注释
    merged_df['annotation'] = annotate_rows(merged_df, annotation_dict)

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    merged_df.to_csv(output_csv, index=False)
    print(f"合并完成：{output_csv}")

# 主处理函数：指定细胞系和染色体
def process_cell_line(cell_line, chrom_list, base_root, gene_map):
    cre_base_dir = f"./inputs/output/{cell_line}/up_down_CRE/all_0703"
    attn_base_dir = f"{base_root}/attn_result/pretrain/concat_32_global_add_hic/{cell_line}"
    output_dir = f"{base_root}/cre_with_score/{cell_line}"
    bed_path = f"./inputs/output/{cell_line}/{cell_line}_DNA.bed"

    os.makedirs(output_dir, exist_ok=True)

    annotation_dict = load_annotation_bed(bed_path, chrom_list)

    # cre_pattern = os.path.join(cre_base_dir, "chr*_up_down_cCRE.csv")
    # csv_files = sorted(glob.glob(cre_pattern))
    # for csv_path in csv_files:
    #     df = pd.read_csv(csv_path)
    #     df['gene_name'] = df['gene_id'].map(gene_map).astype(str)
    #     df.to_csv(csv_path, index=False)
    #     print(f"添加 gene_name 完成：{os.path.basename(csv_path)}")

    for chrom in chrom_list:
        print(f"正在处理:{cell_line}-{chrom}")
        attn_csv = os.path.join(attn_base_dir, f"{chrom}_log_norm_with_norm", 'attention_results.csv')
        cre_csv = os.path.join(cre_base_dir, f"{chrom}_up_down_cCRE.csv")
        output_csv = os.path.join(output_dir, f"{chrom}_processed_with_scores.csv")

        if os.path.exists(attn_csv) and os.path.exists(cre_csv):
            merge_attention_to_elements(attn_csv, cre_csv, output_csv, annotation_dict)
        else:
            if not os.path.exists(attn_csv):
                print(f"[缺少文件]  attention_results.csv: {attn_csv}")
            if not os.path.exists(cre_csv):
                print(f"[缺少文件]  cCRE.csv: {cre_csv}")
            print(f"缺少文件，跳过：{chrom}")

if __name__ == "__main__":
    gtf_path = './inputs/data/reference/hg38/gencode.v29.annotation.gtf'
    base_root = './work/output'

    cell_lines = ['IMR90']
    target_chroms = ['chr1', 'chr2','chr3','chr4','chr5','chr6','chr7','chr8','chr9','chr10',
              'chr11','chr12','chr13','chr14','chr15','chr16','chr17','chr18','chr19','chr20',
              'chr21','chr22',]
    gene_map = parse_gtf_geneid_to_name(gtf_path)

    for cell_line in cell_lines:
        print(f"开始处理细胞系：{cell_line}")
        process_cell_line(cell_line, target_chroms, base_root, gene_map)
