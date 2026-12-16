import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

pd.set_option('display.max_columns', None)

df = pd.read_csv("/data1/lixr/output/cre_with_score/ONLY_K562_with_norm/CRE-enhancer_with_norm.csv")
print(df.columns)
print(f"原始行数：{len(df)}")

df['Label_enhancer_df'] = df['Label_enhancer_df'].astype(str).str.upper().map({'TRUE': 1, 'FALSE': 0})

# 直接使用在基因内全部有效 cCRE 上计算好的 normalized_attn_score (RCS_norm)
score_col = 'normalized_attn_score'
auc = roc_auc_score(df['Label_enhancer_df'], df[score_col])
print(f"AUC: {auc:.4f}")

# 存储每条染色体的 AUC
auc_list = []
target_chroms = [
    'chr1', 'chr2', 'chr3', 'chr4', 'chr5', 'chr6', 'chr7', 'chr8',
    'chr9', 'chr10', 'chr11', 'chr12', 'chr13', 'chr14', 'chr15', 'chr16',
    'chr17', 'chr18', 'chr19', 'chr20', 'chr21', 'chr22'
]

for chrom, group in df.groupby('chrom'):
    if chrom not in target_chroms:
        continue
    pos_count = (group['Label_enhancer_df'] == 1).sum()
    neg_count = (group['Label_enhancer_df'] == 0).sum()
    if pos_count == 0 or neg_count == 0:
        print(f"[跳过] {chrom}: 只有一个类别标签，无法计算 AUC")
        continue
    chrom_auc = roc_auc_score(group['Label_enhancer_df'], group[score_col])
    auc_list.append({'chrom': chrom, 'AUC': chrom_auc, 'Positive': pos_count, 'Negative': neg_count})

auc_df = pd.DataFrame(auc_list)
print("\n[每条染色体 AUC 及标签分布]:")
print(auc_df)

mean_auc = auc_df['AUC'].mean()
print(f"\n[所有染色体 AUC 均值]: {mean_auc:.4f}")