import pandas as pd
import pybedtools

def analyze_hub_loop_overlap_pybedtools_direct_nodup(hub_summary_csv, bedpe_path, top_n=20):
    """
    直接使用 hub_df 中的 chrom/start/end 与 loop 锚点重叠 >= 90% 判断，去除重复区域。
    """

    # =============== 加载前 Top N hub 元件 ===============
    hub_df = pd.read_csv(hub_summary_csv)
    print(hub_df.head())

    if not all(col in hub_df.columns for col in ["chrom", "start", "end"]):
        raise ValueError("hub_summary_csv 中必须包含 'chrom', 'start', 'end' 列。")

    # 去重（去除完全相同 chrom/start/end/element 的行）
    hub_df = hub_df.drop_duplicates(subset=["chrom", "start", "end", "element"]).copy()

    # 保留 top_n
    top_hub = hub_df.head(top_n).copy()
    print(f"\n检测到去重后前 {top_n} 个 hub 元件：")
    print(top_hub)

    # =============== 创建 Hub 元件 BedTool ===============
    hub_bed_lines = [
        f"{row['chrom']}\t{int(row['start'])}\t{int(row['end'])}\t{row['element']}"
        for _, row in top_hub.iterrows()
    ]
    hub_bed = pybedtools.BedTool('\n'.join(hub_bed_lines), from_string=True)

    # =============== 加载 Loop 锚点 ===============
    loop_df = pd.read_csv(bedpe_path, sep='\t', header=None, comment="#")
    anchor_lines = []

    for _, row in loop_df.iterrows():
        for chrom_col, start_col, end_col in [(0, 1, 2), (3, 4, 5)]:
            chrom = row[chrom_col]
            start = int(row[start_col])
            end = int(row[end_col])
            anchor_lines.append(f"{chrom}\t{start}\t{end}")

    anchors_bed = pybedtools.BedTool('\n'.join(anchor_lines), from_string=True)

    # =============== 执行交集 ===============
    intersect = hub_bed.intersect(anchors_bed, wa=True, wb=True)

    matched_elements = set()
    detailed = []

    for interval in intersect:
        chrom_hub, start_hub, end_hub, element = interval[0], int(interval[1]), int(interval[2]), interval[3]
        chrom_anchor, start_anchor, end_anchor = interval[4], int(interval[5]), int(interval[6])

        overlap_start = max(start_hub, start_anchor)
        overlap_end = min(end_hub, end_anchor)
        overlap_len = max(0, overlap_end - overlap_start)
        hub_len = end_hub - start_hub

        overlap_ratio = overlap_len / hub_len if hub_len > 0 else 0

        if overlap_ratio >= 0.5:
            matched_elements.add(element)
            detailed.append({
                "element": element,
                "chrom": chrom_hub,
                "start": start_hub,
                "end": end_hub,
                "anchor_start": start_anchor,
                "anchor_end": end_anchor,
                "overlap_bp": overlap_len,
                "hub_len": hub_len,
                "overlap_ratio": overlap_ratio
            })

    matched_count = len(matched_elements)
    print(f"\nTop {top_n} hub 元件（去重后）中与 loop 锚点重叠 >= 50% 的数量: {matched_count}")
    print(f"匹配概率: {matched_count}/{top_n} = {matched_count / top_n:.2%}")

    if detailed:
        detailed_df = pd.DataFrame(detailed)
        save_path = "./inputs/output/GM12878/analyze/hub/chr1/hub_loop_match_detail_90percent_nodup.csv"
        detailed_df.to_csv(save_path, index=False)
        print(f"详细匹配结果已保存至 {save_path}")
    else:
        print("未检测到任何重叠 ≥90% 的匹配。")

# ====== 执行 ======
hub_summary_csv = "./inputs/output/GM12878/analyze/hub/chr1/GM12878_chr1_attention_hub_summary.csv"
loop_file = "./inputs/output/GM12878/analyze/loop/ENCFF041XLP.bedpe"

analyze_hub_loop_overlap_pybedtools_direct_nodup(
    hub_summary_csv,
    loop_file,
    top_n=1000
)
