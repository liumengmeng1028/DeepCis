import pandas as pd
import pybedtools

# ========================
# 输入路径
# ========================
loop_match_csv = "./inputs/output/GM12878/analyze/hub/chr1/hub_loop_match_detail_90percent_nodup.csv"
enhancer_match_csv = "./inputs/output/GM12878/analyze/hub/chr1/GM12878_chr1_attention_hub_summary_enhancer_overlap_detail.csv"
superenhancer_bed = "./inputs/output/GM12878/analyze/enhancer/GM12878_superenhancer_hg38.bed"

# ========================
# 读取 CSV 并提取 element 集合
# ========================
loop_df = pd.read_csv(loop_match_csv)
enhancer_df = pd.read_csv(enhancer_match_csv)

loop_elements = set(loop_df['element'].astype(str))
enhancer_elements = set(enhancer_df['element'].astype(str))

overlap_elements = loop_elements & enhancer_elements
print(overlap_elements)

print(f"与 loop 匹配元素数量：{len(loop_elements)}")
print(f"与 enhancer 匹配元素数量：{len(enhancer_elements)}")
print(f"同时与 loop 和 enhancer 匹配的元素数量：{len(overlap_elements)}")

# ========================
# 读取 superenhancer.bed
# ========================
super_bed = pybedtools.BedTool(superenhancer_bed)
print(super_bed)

# ========================
# 构建 overlap_elements 的 BedTool 并与 superenhancer 重叠
# ========================
# 假设 loop_match_csv / enhancer_match_csv 包含 ["chrom","start","end","element"] 列（如果不是请告诉我）
overlap_df = loop_df[loop_df['element'].astype(str).isin(overlap_elements)][["chrom", "start", "end", 'element']].drop_duplicates()

overlap_bed = pybedtools.BedTool.from_dataframe(overlap_df)

# 使用 reciprocal 80% overlap
intersect = overlap_bed.intersect(
    super_bed,
    f=1,        # overlap_bed 必须 100% 被 super_bed 覆盖
    r=False,       # reciprocal (限制 query 完全在 reference 内)
    wa=True,      # 返回 overlap_bed 的内容
    u=True        # 去重
)

intersect_df = intersect.to_dataframe(names=["chrom", "start", "end", "element"])
print(intersect_df)

print(f"与 superenhancer 80% reciprocal overlap 的数量：{intersect_df.shape[0]}")
print(f"匹配到的元素列表：")
print(intersect_df["element"].tolist())
