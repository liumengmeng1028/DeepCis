import os

import pandas as pd

def parse_gtf_geneid_to_name(gtf_path):
    geneid2name = {}
    with open(gtf_path, 'rt') as f:
        for line in f:
            if line.startswith('#'):
                continue
            fields = line.strip().split('\t')
            if fields[2] != 'gene':
                continue
            attr_field = fields[8]
            attrs = {}
            for attr in attr_field.strip().split(';'):
                if attr.strip() == '':
                    continue
                key, value = attr.strip().split(' ', 1)
                attrs[key] = value.strip('"')
            gene_id = attrs.get('gene_id')
            gene_name = attrs.get('gene_name')
            if gene_id and gene_name:
                geneid2name[gene_id] = gene_name
    return geneid2name

gtf_file = r'./tracks/output/gencode.v29.annotation.gtf'
expr_file = r"./tracks/output/cell/GM12878/RNA/GM12878_gene_tss_by_max_expr.csv"
result_dir_gene = r'./tracks/output/cell/GM12878/analyze/active_gene'
result_dir_TF = r'./tracks/output/cell/GM12878/analyze/active_TF'
os.makedirs(result_dir_gene, exist_ok=True)
os.makedirs(result_dir_TF, exist_ok=True)

expr_df = pd.read_csv(expr_file)
geneid2name_dict = parse_gtf_geneid_to_name(gtf_file)
expr_df['gene_name'] = expr_df['gene_id'].map(geneid2name_dict)
active_gene_df = expr_df[expr_df['gene_average'] > 5]
print(len(active_gene_df))
active_gene_df.to_csv(os.path.join(result_dir_gene, 'GM12878_active_gene.csv'), index=False)

tf_file = r"./tracks/output/allTFs_hg38.txt"

with open(tf_file, 'r') as f:
    tf_list = [line.strip() for line in f if line.strip()]

tf_set = set(tf_list)

expr_tf_df = expr_df[expr_df['gene_name'].isin(tf_set)]

active_tf_df = expr_tf_df[expr_tf_df['gene_average'] > 5]
print(f"筛选出 {len(active_tf_df)} 个活跃表达的转录因子")
active_tf_df.to_csv(os.path.join(result_dir_TF, 'GM12878_active_TF.csv'), index=False)
