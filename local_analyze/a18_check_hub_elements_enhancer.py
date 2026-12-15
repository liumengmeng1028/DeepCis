import pandas as pd
import pybedtools

def analyze_hub_enhancer_overlap(hub_summary_csv, enhancer_bed, top_n=20, min_overlap_ratio=0.1):
    """
    判断 Top N hub 元件是否与 GM12878 enhancer 重叠 >= min_overlap_ratio
    """
    # =============== 加载 Hub 元件 ===============
    hub_df = pd.read_csv(hub_summary_csv)
    hub_df = hub_df.drop_duplicates(subset=["chrom", "start", "end", "element"])
    top_hub = hub_df.head(top_n).copy()

    print(f"加载 Top {top_n} hub 元件（去重后）：{len(top_hub)} 条")

    # =============== 构造 hub BedTool ===============
    hub_bed_lines = [
        f"{row['chrom']}\t{int(row['start'])}\t{int(row['end'])}\t{row['element']}"
        for _, row in top_hub.iterrows()
    ]
    hub_bed = pybedtools.BedTool('\n'.join(hub_bed_lines), from_string=True)

    # =============== 加载 Enhancer BedTool ===============
    enhancer_bedtool = pybedtools.BedTool(enhancer_bed)

    # =============== 执行交集 ===============
    intersect = hub_bed.intersect(enhancer_bedtool, wa=True, wb=True)

    matched_elements = set()
    detailed = []

    for interval in intersect:
        chrom_hub, start_hub, end_hub, element = interval[0], int(interval[1]), int(interval[2]), interval[3]
        chrom_enh, start_enh, end_enh = interval[4], int(interval[5]), int(interval[6])

        overlap_start = max(start_hub, start_enh)
        overlap_end = min(end_hub, end_enh)
        overlap_len = max(0, overlap_end - overlap_start)
        hub_len = end_hub - start_hub

        overlap_ratio = overlap_len / hub_len if hub_len > 0 else 0

        if overlap_ratio >= min_overlap_ratio:
            matched_elements.add(element)
            detailed.append({
                "element": element,
                "chrom": chrom_hub,
                "start": start_hub,
                "end": end_hub,
                "enhancer_chrom": chrom_enh,
                "enhancer_start": start_enh,
                "enhancer_end": end_enh,
                "overlap_bp": overlap_len,
                "hub_len": hub_len,
                "overlap_ratio": overlap_ratio
            })

    matched_count = len(matched_elements)
    print(f"\nTop {top_n} hub 元件中与 enhancer 重叠 >= {min_overlap_ratio*100:.1f}% 的数量: {matched_count}")
    print(f"匹配概率: {matched_count}/{top_n} = {matched_count / top_n:.2%}")

    if detailed:
        detailed_df = pd.DataFrame(detailed)
        save_path = hub_summary_csv.replace(".csv", f"_enhancer_overlap_detail.csv")
        detailed_df.to_csv(save_path, index=False)
        print(f"详细匹配结果已保存至 {save_path}")
    else:
        print("未检测到任何重叠的匹配。")

# ====== 执行 ======
hub_summary_csv = "./inputs/output/GM12878/analyze/hub/chr1/GM12878_chr1_attention_hub_summary.csv"
enhancer_bed = "./inputs/output/GM12878/analyze/enhancer/GM12878_tpenhancer_hg38.bed"  # 请替换为你的增强子 bed 文件路径

analyze_hub_enhancer_overlap(
    hub_summary_csv=hub_summary_csv,
    enhancer_bed=enhancer_bed,
    top_n=1000,
    min_overlap_ratio=0.5  # 可根据需要设为 0, 0.5, 0.9 等
)
