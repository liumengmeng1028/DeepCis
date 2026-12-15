import os
import pandas as pd
import numpy as np
from collections import defaultdict
from tqdm import tqdm
from scipy.stats import fisher_exact

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)      # 显示所有行
pd.set_option('display.width', None)  # 自动换行宽度为无限

# ---------- 路径配置 ----------
score_dir = "./tracks/output/attention_result/GM12878/pretrain/concat_32_hic/merged_with_elements"
fimo_file = "./tracks/output/cell/GM12878/analyze/fimo_results/fimo_with_tf_names.csv"
gtf_file = "./tracks/output/gencode.v29.annotation.gtf"
expr_file = "./tracks/output/cell/GM12878/RNA/GM12878_gene_tss_by_max_expr.csv"
tf_file = "./tracks/output/allTFs_hg38.txt"

# ---------- 函数：从GTF读取gene_id -> gene_name ----------
def parse_gtf_geneid_to_name(gtf_path):
    geneid2name = {}
    with open(gtf_path, 'r') as f:
        for line in f:
            if line.startswith('#') or 'gene_id' not in line:
                continue
            fields = line.strip().split('\t')
            if fields[2] != 'gene':
                continue
            attr_field = fields[8]
            attrs = {kv.split()[0]: kv.split()[1].strip('"') for kv in attr_field.strip(';').split('; ') if ' ' in kv}
            gene_id = attrs.get("gene_id", "")
            gene_name = attrs.get("gene_name", "")
            if gene_id and gene_name:
                geneid2name[gene_id] = gene_name
    return geneid2name

# ---------- 读取表达信息并筛选活跃 TF ----------
expr_df = pd.read_csv(expr_file)
geneid2name = parse_gtf_geneid_to_name(gtf_file)
expr_df['gene_name'] = expr_df['gene_id'].map(geneid2name)
expr_df.to_csv(expr_file, index=False)
print(f"已保存带gene_name的表达文件到:{expr_file}")

with open(tf_file, 'r') as f:
    tf_list = [line.strip() for line in f if line.strip()]
tf_set = set(tf_list)

expr_tf_df = expr_df[expr_df['gene_name'].isin(tf_set)]
active_tf_df = expr_tf_df[expr_tf_df['gene_average'] > 1]
active_tf_names = set(active_tf_df['gene_name'])
print(f"筛选出 {len(active_tf_names)} 个活跃转录因子")

# ---------- 读取 motif 匹配结果 ----------
fimo_df = pd.read_csv(fimo_file)
fimo_df[['chrom', 'fimo_start', 'fimo_end']] = fimo_df['sequence name'].str.extract(r'(chr[\w]+):(\d+)-(\d+)')
fimo_df['fimo_start'] = fimo_df['fimo_start'].astype(int)
fimo_df['fimo_end'] = fimo_df['fimo_end'].astype(int)

# ---------- 仅保留活跃TF的 motif 匹配 ----------
fimo_df = fimo_df[fimo_df['TF_name'].isin(active_tf_names)]
print(fimo_df)

# ---------- 加载所有元件得分 ----------
all_scores = []
element_by_chr = defaultdict(list)

for chrom_file in tqdm(os.listdir(score_dir)):
    if not chrom_file.startswith("chr") or not chrom_file.endswith("_with_scores.csv"):
        continue
    chrom = chrom_file.split('_')[0]
    df = pd.read_csv(os.path.join(score_dir, chrom_file))
    if df.empty or "start" not in df.columns or "score" not in df.columns:
        continue
    df = df.dropna(subset=["score"])
    for _, row in df.iterrows():
        element_by_chr[chrom].append({"start": row["start"], "end": row["end"], "score": row["score"]})
        all_scores.append(row["score"])

all_scores = pd.Series(all_scores)
# 排序所有元素分数，获取索引
sorted_elements = sorted(
    [(chrom, ele["start"], ele["end"], ele["score"]) for chrom, elements in element_by_chr.items() for ele in elements],
    key=lambda x: x[3],  # 按 score 排序
    reverse=True         # 从高到低
)

num_total = len(sorted_elements)
top_k = int(num_total * 0.5)  # 前 10%
print(top_k)
bottom_k = int(num_total * 0.5)  # 后 10%
print(bottom_k)

# 提取高分和低分元件集合（只保留坐标用于匹配）
high_elements = set((chrom, start, end) for chrom, start, end, _ in sorted_elements[:top_k])
low_elements = set((chrom, start, end) for chrom, start, end, _ in sorted_elements[-bottom_k:])

# ---------- 统计 motif 匹配在高/低分中的次数 ----------
tf_motif_counts = defaultdict(lambda: {"high": 0, "low": 0})
for _, row in fimo_df.iterrows():
    coord = (row["chrom"], row["fimo_start"], row["fimo_end"])
    tf_name = row["TF_name"]
    if coord in high_elements:
        tf_motif_counts[tf_name]["high"] += 1
    elif coord in low_elements:
        tf_motif_counts[tf_name]["low"] += 1

# ---------- 统计检验 ----------
num_high = len(high_elements)
num_low = len(low_elements)

motif_count_df = pd.DataFrame([
    {
        "TF": tf,
        "motif_in_high": counts["high"],
        "motif_in_low": counts["low"],
        "log2_ratio": np.log2((counts["high"] + 1) / (counts["low"] + 1))
    }
    for tf, counts in tf_motif_counts.items()
])

motif_count_df['p_value'] = None
motif_count_df['odds_ratio'] = None

for idx, row in motif_count_df.iterrows():
    a, c = row['motif_in_high'], row['motif_in_low']
    b, d = num_high - a, num_low - c
    contingency_table = [[a, b], [c, d]]
    or_, p = fisher_exact(contingency_table, alternative='greater')
    motif_count_df.at[idx, 'p_value'] = p
    motif_count_df.at[idx, 'odds_ratio'] = or_

motif_count_df['p_value_sci'] = motif_count_df['p_value'].apply(lambda x: f"{x:.2e}" if x > 0 else "<1e-300")
motif_count_df = motif_count_df.sort_values("p_value")

# ---------- 输出 ----------
print(motif_count_df)
motif_count_df.to_csv("./tracks/output/validation/motif_validation/active_tf_motif_enrichment.csv", index=False)
