# 将两种形式的RNA合并

import pandas as pd

df_brief = pd.read_csv('./inputs/data/RNA/Panc1/RNA_brief.csv')
df_detail = pd.read_csv('./inputs/data/RNA/Panc1/RNA_detail.csv')

# 内连接，保留同时存在于两个文件中的gene_id
merged_df = df_brief.merge(df_detail, on='gene_id', how='inner')

# 提取所有 tpm 表达值的列名（自动识别 tpm_ 开头的列）
tpm_cols = [col for col in merged_df.columns if col.startswith('tpm_')]

# 计算每行的均值
merged_df['gene_average'] = merged_df[tpm_cols].mean(axis=1)

merged_df.to_csv('./inputs/data/RNA/Panc1/RNA_combined.csv', index=False)
print('合并的基因表达值已经保存成功')
