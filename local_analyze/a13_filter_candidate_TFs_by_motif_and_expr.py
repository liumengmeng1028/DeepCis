import pandas as pd

motif_path = "./tracks/output/cell/GM12878/analyze/homer/knownResults.txt"
expr_file = './tracks/output/cell/GM12878/RNA/GM12878_gene_tss_by_max_expr.csv'

# === Step 1: 筛选 q-value < 1e-2 的转录因子 ===
motif_df =pd.read_csv(motif_path, sep='\t')
print(motif_df.columns)
motif_df = motif_df[motif_df['q-value (Benjamini)'] < 5e-2].copy()

# 提取转录因子名
motif_df['TF'] = motif_df['Motif Name'].str.extract(r'^([^\(/]+)')
print(len(motif_df))

# 去重
HOMER_candidate_TFs = motif_df['TF'].dropna().unique()
print(sorted(HOMER_candidate_TFs))
print(f'初步筛选出{len(HOMER_candidate_TFs)}个显著候选motif')

# 读取 ENCODE TF ChIP 文件
chip_df = pd.read_csv("./tracks/output/cell/GM12878/analyze/GM12878_TF_chip.txt", sep="\t")
chip_df['TF_name'] = chip_df["Experiment target"].str.replace("-human", "", regex=False)
print("数据库有的TF：", sorted(chip_df['TF_name'].unique()))

# 进行筛选：TF 名是否在候选列表中
matched_df = chip_df[chip_df['TF_name'].isin(HOMER_candidate_TFs)].copy()
matched_df.to_csv('./tracks/output/cell/GM12878/analyze/GM12878_filter_TF_chip.txt', sep='\t', index=False)

# 输出匹配数量和 TF 名
print(f"候选 TF 数量：{len(HOMER_candidate_TFs)}")
print(f"匹配到的 TF 数量：{matched_df['TF_name'].nunique()} 个")
print("匹配的 TF 名：", matched_df['TF_name'].unique())



# === Step 2: 读取表达文件，保留表达较高的 TF ===
expr_file = r"./tracks/output/cell/GM12878/RNA/GM12878_gene_tss_by_max_expr.csv"
expr_df = pd.read_csv(expr_file)
match_tf = [tf for tf in matched_df['TF_name'].unique() if tf in expr_df['gene_name'].values]
print(f"匹配上的转录因子有{len(match_tf)}个")

# 设置表达阈值（如 TPM >= 0）
active_expr_df = expr_df[expr_df['gene_average'] >= 0]
# 找到候选 TF 中表达的那些
final_tf = [tf for tf in matched_df['TF_name'].unique() if tf in active_expr_df['gene_name'].values]
print(final_tf)
print(f"\n最终筛选出表达活跃的TF共{len(final_tf)}个")
