# 获取每个细胞系启动子的位置
import os

import pandas as pd

input_base = "./work/data/RNA"
output_base = "./work/data/Promoter"
os.makedirs(output_base, exist_ok=True)

cell_lines = ["GM12878", "K562", "HCT116", "HeLaS3", "HepG2", "IMR90", "Panc1", "H1"]

# 启动子范围（以TSS为中心）
def get_promoter_region(tss, strand, flank=1000):
    start = max(0, tss - flank)
    end = tss + flank
    return start, end

for cell in cell_lines:
    input_path = f'{input_base}/{cell}/{cell}_gene_tss_by_max_expr.csv'
    output_path = f'{output_base}/{cell}_promoters.tsv'

    df = pd.read_csv(input_path, sep=',')

    # 提取启动子区域
    promoter_rows = []
    for _, row in df.iterrows():
        gene_id = row['gene_id']
        chrom = row['chrom']
        tss = int(row['tss'])
        strand = row['strand']
        start, end = get_promoter_region(tss, strand)
        promoter_rows.append([gene_id, chrom, start, end, tss])

    promoter_df = pd.DataFrame(promoter_rows, columns=['gene_id', 'chrom', 'start', 'end', 'tss'])
    promoter_df.to_csv(output_path, sep='\t', index=False)
    print(len(promoter_df))
    print(f'已保存启动子文件：{output_path}')
