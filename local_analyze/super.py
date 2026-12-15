import pandas as pd
import pybedtools
from glob import glob

# ======= 配置 =======
superenhancer_bed = "./inputs/output/GM12878/analyze/enhancer/GM12878_superenhancer_hg38.bed"
cre_dir = "./inputs/output/GM12878/up_down_CRE/cre_with_score/"
chrom_list = ['chr1']

# ======= 加载 Super Enhancer BedTool =======
se_bed = pybedtools.BedTool(superenhancer_bed)

total_cre = 0
total_overlap = 0

for chrom in chrom_list:
    cre_csv = f"{cre_dir}/{chrom}_processed_with_scores.csv"
    try:
        cre_df = pd.read_csv(cre_csv)
    except FileNotFoundError:
        print(f"{cre_csv} not found, skipping.")
        continue

    # 提取前三列并转为 BedTool
    cre_bed = pybedtools.BedTool.from_dataframe(cre_df[["chrom", "start", "end"]])

    # 使用 reciprocal overlap ≥80%，即 CRE 完全落在 SE 中
    overlap = cre_bed.intersect(se_bed, f=1, r=False, wa=True, u=True)

    num_cre = cre_df.shape[0]
    num_overlap = len(overlap)

    print(f"{chrom}: Total CRE = {num_cre}, Overlap with SE = {num_overlap}")
    total_cre += num_cre
    total_overlap += num_overlap

print("=" * 50)
print(f"Total CRE across all chromosomes: {total_cre}")
print(f"Total CRE overlapping SE (≥80% reciprocal): {total_overlap}")
print(f"Percentage: {total_overlap / total_cre * 100:.2f}%")
