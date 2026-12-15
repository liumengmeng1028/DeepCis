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
            attr = fields[8]
            if 'gene_id' in attr and 'gene_name' in attr:
                gene_id = attr.split('gene_id "')[1].split('"')[0]
                gene_name = attr.split('gene_name "')[1].split('"')[0]
                gene_map[gene_id] = gene_name
    return gene_map

# 合并调控元件和分数
def merge_attention_to_elements(attn_csv, cre_csv, output_csv):
    attn_df = pd.read_csv(attn_csv)
    cre_df = pd.read_csv(cre_csv)

    attn_df['gene_id'] = attn_df['sample_key'].str.extract(r'(ENSG\d+\.\d+)')

    # 拆分 top_E_pos / scores / distances 为列表
    attn_df['top_E_pos'] = attn_df['top_E_pos'].astype(str).str.split(',')
    attn_df['attn_score'] = attn_df['attn_score'].astype(str).str.split(',')
    attn_df['distance_to_g'] = attn_df['distance_to_g'].astype(str).str.split(',')

    # 每个元素拆成多行
    attn_expanded = attn_df.explode(['top_E_pos', 'attn_score', 'distance_to_g'])

    # 转换类型
    attn_expanded['top_E_pos'] = attn_expanded['top_E_pos'].astype(int)
    attn_expanded['attn_score'] = attn_expanded['attn_score'].astype(float)
    attn_expanded['distance_to_g'] = attn_expanded['distance_to_g'].astype(int)

    # 重命名
    attn_expanded.rename(columns={
        'top_E_pos': 'start',
    }, inplace=True)

    # 合并到CRE表
    merged_df = pd.merge(cre_df, attn_expanded[['gene_id', 'start', 'attn_score', 'distance_to_g', 'G_pos']],
                         on=['gene_id', 'start'], how='left')
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    merged_df.to_csv(output_csv, index=False)
    print(f"合并完成，保存至：{output_csv}")

def process_chrom(chrom, attn_base_dir, cre_base_dir, output_dir):
    print(f"正在处理：{chrom}")
    attn_csv = os.path.join(attn_base_dir, f'{chrom}_log_norm', 'attention_results.csv')
    cre_csv = os.path.join(cre_base_dir, f"{chrom}_up_down_cCRE.csv")
    output_csv = os.path.join(output_dir, f"{chrom}_processed_with_scores.csv")

    if os.path.exists(attn_csv) and os.path.exists(cre_csv):
        merge_attention_to_elements(attn_csv, cre_csv, output_csv)
    else:
        print(f"[!]跳过{chrom}，缺少文件")

gtf_path = './tracks/output/gencode.v29.annotation.gtf'
cre_base_dir = './tracks/output/cell/GM12878/up_down_CRE/all'
attn_base_dir = './tracks/output/attn_results/pretrain/concat_32_hic/GM12878'
output_dir = './tracks/output/cell/GM12878/up_down_CRE/cre_with_score'

pattern = os.path.join(cre_base_dir, 'chr*_up_down_cCRE.csv')
csv_files = sorted(glob.glob(pattern))
# 解析GTF
gene_id_to_name = parse_gtf_geneid_to_name(gtf_path)
print(gene_id_to_name)

for csv_path in csv_files:
    print(f"处理文件：{csv_path}")
    df = pd.read_csv(csv_path)

    # 映射 gene_name
    df['gene_name'] = df['gene_id'].map(gene_id_to_name).astype(str)
    df.to_csv(csv_path, index=False)
    print(f"已添加名字列并覆盖保存：{os.path.basename(csv_path)}")


chroms = ['chr1', 'chr2', 'chr3', 'chr4', 'chr5', 'chr6', 'chr7', 'chr8',
          'chr9', 'chr10', 'chr11', 'chr12', 'chr13', 'chr14', 'chr15',
          'chr16', 'chr17', 'chr18', 'chr19', 'chr20', 'chr21','chr22']

for chrom in chroms:
    process_chrom(chrom, attn_base_dir, cre_base_dir, output_dir)
    print(f"{chrom} add attention finished!")
