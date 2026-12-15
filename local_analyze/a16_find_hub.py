import os
import pandas as pd
from collections import Counter

# =======================
# 参数
# =======================
attn_csv_dir = "./inputs/output/attn_result/pretrain/concat_32_hic/GM12878/chr1_log_norm/cre_attn_csvs"
top_percent = 0.1
output_summary_path = "./inputs/output/GM12878/analyze/hub/chr1/GM12878_chr1_attention_hub_summary.csv"
output_detail_path = "./inputs/output/GM12878/analyze/hub/chr1/GM12878_chr1_attention_hub_detail.csv"

# cre_with_score 文件路径（自动根据 chr 解析）
chrom = "chr1"
cre_score_csv = f"./inputs/output/GM12878/up_down_CRE/cre_with_score/{chrom}_processed_with_scores.csv"

# =======================
# 主处理函数
# =======================
def process_attention_matrices(folder, top_percent=0.1):
    counter = Counter()
    detailed_records = []

    file_list = [f for f in os.listdir(folder) if f.endswith(".csv")]
    total_files = len(file_list)

    for idx_file, file in enumerate(file_list, 1):
        print(f"[{idx_file}/{total_files}] Processing file: {file}")
        file_path = os.path.join(folder, file)
        df = pd.read_csv(file_path, sep=',', index_col=0)
        cols = df.columns.tolist()

        n_top = max(1, int(len(cols) * top_percent))

        for idx, row in df.iterrows():
            # 获取 top N 值及对应列名
            top_indices = row.nlargest(n_top).index.tolist()
            top_values = row.nlargest(n_top).values.tolist()

            for col_name, val in zip(top_indices, top_values):
                # 屏蔽对角线（不计自身对自身注意力）
                if col_name == idx:
                    continue

                counter[col_name] += 1
                detailed_records.append({
                    "file": file,
                    "row_element": idx,
                    "target_element": col_name,
                    "attn_score": val
                })

        if idx_file % 50 == 0 or idx_file == total_files:
            print(f"Finished {idx_file}/{total_files} files.")

    # 转为 DataFrame
    summary_df = pd.DataFrame(counter.items(), columns=["element", "count"]).sort_values("count", ascending=False)
    detail_df = pd.DataFrame(detailed_records)

    return summary_df, detail_df

# =======================
# 将 chrom, start, end 合并进 summary_df
# =======================
def merge_with_cre_score(summary_df, cre_score_csv):
    # 加载 cre_with_score 文件
    cre_df = pd.read_csv(cre_score_csv)

    # 取 chrom, start, end 三列
    cre_df_sub = cre_df[['chrom', 'start', 'end']].copy()

    # 为便于匹配，统一 element 和 start 为 int
    summary_df['element'] = summary_df['element'].astype(int)
    cre_df_sub['start'] = cre_df_sub['start'].astype(int)

    # 进行左连接，where element == start
    merged_df = summary_df.merge(
        cre_df_sub,
        left_on='element',
        right_on='start',
        how='left'
    )

    # 调整列顺序
    cols_order = ['element', 'count', 'chrom', 'start', 'end']
    merged_df = merged_df[cols_order]

    return merged_df

# =======================
# 执行
# =======================
if __name__ == "__main__":
    print(f"Scanning folder: {attn_csv_dir}")
    summary_df, detail_df = process_attention_matrices(attn_csv_dir, top_percent=top_percent)

    # 合并 chrom, start, end
    merged_summary_df = merge_with_cre_score(summary_df, cre_score_csv)

    merged_summary_df.to_csv(output_summary_path, index=False)
    print(f"Hub summary saved to: {output_summary_path}")

    detail_df.to_csv(output_detail_path, index=False)
    print(f"Detail records saved to: {output_detail_path}")

    # 打印 Top 20 Hub 元件
    print("\nTop 20 hub elements:")
    print(merged_summary_df.head(20))
