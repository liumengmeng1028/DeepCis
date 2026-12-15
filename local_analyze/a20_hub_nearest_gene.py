import pandas as pd
import numpy as np

# 路径和输入
tss_csv = "./inputs/output/GM12878/RNA/GM12878_gene_tss_by_max_expr.csv"
knockout_positions = [150567335, 111620296, 221741838, 111200101, 203273652]

# 加载基因TSS信息，假设chrom列格式为chr1, chr2等
df = pd.read_csv(tss_csv)
print(df.columns)

# 简化，只考虑染色体为chr6（根据你的knockout_positions所在染色体调整）
# 这里假设knockout_positions都是chr6的，如果不是，需按染色体分开查找
chrom_of_interest = "chr1"
df_chr = df[df["chrom"] == chrom_of_interest].copy()

def find_nearest_gene(pos, df_tss):
    # 计算距离
    df_tss['dist'] = np.abs(df_tss['tss'] - pos)
    nearest_row = df_tss.loc[df_tss['dist'].idxmin()]
    return nearest_row

results = []
for pos in knockout_positions:
    nearest_gene = find_nearest_gene(pos, df_chr)
    results.append({
        "knockout_position": pos,
        "gene_id": nearest_gene["gene_id"],
        "chrom": nearest_gene["chrom"],
        "tss": nearest_gene["tss"],
        "strand": nearest_gene["strand"],
        "distance_to_tss": nearest_gene["dist"]
    })

result_df = pd.DataFrame(results)
print(result_df)
