import pandas as pd
from sklearn.metrics import roc_auc_score
import pandas as p
import numpy as np

pd.set_option('display.max_columns', None)

df = pd.read_csv("./work/output/cre_with_score/ONLY_K562_with_norm/CRE-enhancer_with_norm.csv")
print(df.columns)
print(f"原始行数：{len(df)}")



df['Label_enhancer_df'] = df['Label_enhancer_df'].astype(str).str.upper().map({'TRUE':1, 'FALSE':0})
def softmax_normalize(group):
    group = group.copy()
    scores = group['attn_score'].values
    exp_scores = np.exp(scores - np.max(scores))
    softmax = exp_scores / np.sum(exp_scores)
    group['attn_score_softmax'] = softmax
    return group

df = df.groupby('gene_id', group_keys=False).apply(softmax_normalize)
# # 计算 AUC
auc = roc_auc_score(df['Label_enhancer_df'], df['attn_score_softmax'])

print(f"AUC: {auc:.4f}")

# 存储每条染色体的AUC
auc_list = []
target_chroms = ['chr1', 'chr2', 'chr3', 'chr4', 'chr5', 'chr6', 'chr7', 'chr8', 'chr9', 'chr10', 'chr11', 'chr12',
'chr14', 'chr15', 'chr16', 'chr17', 'chr19', 'chr20', 'chr21', 'chr22', 'chr18', 'chr13']
# target_chroms = ['chr19']

for chrom, group in df.groupby('chrom'):
    if chrom not in target_chroms:
        continue
    pos_count = (group['Label_enhancer_df'] == 1).sum()
    neg_count = (group['Label_enhancer_df'] == 0).sum()
    if pos_count == 0 or neg_count == 0:
        # 若标签只有一个类别，无法计算 AUC
        print(f"[跳过] {chrom}: 只有一个类别标签，无法计算 AUC")
        continue
    auc = roc_auc_score(group['Label_enhancer_df'], group['attn_score_softmax'])
    auc_list.append({'chrom': chrom, 'AUC': auc, 'Positive': pos_count, 'Negative': neg_count})

auc_df = pd.DataFrame(auc_list)
print("\n[每条染色体 AUC 及标签分布]:")
print(auc_df)

mean_auc = auc_df['AUC'].mean()
mean_auc = auc_df['AUC'].mean()
print(f"\n[所有染色体 AUC 均值]: {mean_auc:.4f}")
