import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

score_dir = "./inputs/output/GM12878/up_down_CRE/cre_with_score"
dna_bed_path = "./inputs/output/GM12878/GM12878_DNA.bed"
annotated_dir = "./inputs/output/GM12878/analyze/annotated_chr_with_scores"

target_chroms = ["chr1"]
top_percent = 0.1

# 你关注的两组annotation
group1 = ['PLS', 'dELS']
group2 = ['DNase-H3K4me3,CTCF-bound', 'CTCF-only,CTCF-bound']

def select_top_percent_per_gene(df, percent=0.1):
    top_indices = []
    for gene, group in df.groupby("gene_id"):
        n_top = max(1, int(len(group) * percent))
        top = group.nlargest(n_top, "attn_score")
        top_indices.extend(top.index.tolist())
    return df.loc[top_indices]

def plot_annotation_counts(df, title, save_path):
    counts = df['annotation'].value_counts()
    plt.figure(figsize=(10,6))
    counts.plot(kind='bar', color='steelblue')
    plt.xticks(rotation=45, ha='right')
    plt.title(title)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Plot saved to: {save_path}")

def compare_groups_scores(df, group1, group2, title, save_path):
    # 过滤出组1和组2的attn_score
    scores1 = df[df['annotation'].isin(group1)]['attn_score']
    scores2 = df[df['annotation'].isin(group2)]['attn_score']

    # 检查数据量是否足够
    if len(scores1) < 3 or len(scores2) < 3:
        print(f"样本量不足，无法进行统计检验。group1 size: {len(scores1)}, group2 size: {len(scores2)}")
        return

    # Mann-Whitney U test（非参数检验）
    stat, pval = mannwhitneyu(scores1, scores2, alternative='two-sided')
    print(f"{title} Mann-Whitney U test p-value: {pval:.4e}")

    # 绘图
    plt.figure(figsize=(6,6))
    plt.boxplot([scores1, scores2], labels=[f"Group1 ({', '.join(group1)})", f"Group2 ({', '.join(group2)})"])
    plt.title(f"{title}\nMann-Whitney p={pval:.4e}")
    plt.ylabel("Attention Score")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Boxplot saved to: {save_path}")

if __name__ == "__main__":

    os.makedirs(annotated_dir, exist_ok=True)

    for chrom in target_chroms:
        score_file = os.path.join(score_dir, f"{chrom}_processed_with_scores.csv")
        if not os.path.exists(score_file):
            print(f"Score file not found for {chrom}, skipping.")
            continue

        print(f"Processing {chrom}...")
        annotated_df = annotate_score_files([score_file], annotation_dict)

        output_annotated = os.path.join(annotated_dir, f"{chrom}_annotated_with_scores.csv")
        annotated_df.to_csv(output_annotated, index=False)
        print(f"Annotated file saved to: {output_annotated}")

        # 统计并绘制全体元件类型分布
        plot_annotation_counts(
            annotated_df,
            f"{chrom} All CRE Annotation Counts",
            os.path.join(annotated_dir, f"{chrom}_all_annotation_counts.png")
        )

        # 取每个基因top百分比元件
        top_df = select_top_percent_per_gene(annotated_df, percent=top_percent)

        # 统计并绘制top元件类型分布
        plot_annotation_counts(
            top_df,
            f"{chrom} Top {int(top_percent*100)}% CRE Annotation Counts",
            os.path.join(annotated_dir, f"{chrom}_top{int(top_percent*100)}_annotation_counts.png")
        )

        # 对两组annotation在全体中比较
        compare_groups_scores(
            annotated_df,
            group1, group2,
            title=f"{chrom} All CRE Groups Score Comparison",
            save_path=os.path.join(annotated_dir, f"{chrom}_all_CRE_groups_score_boxplot.png")
        )

        # 对两组annotation在top%中比较
        compare_groups_scores(
            top_df,
            group1, group2,
            title=f"{chrom} Top {int(top_percent*100)}% CRE Groups Score Comparison",
            save_path=os.path.join(annotated_dir, f"{chrom}_top{int(top_percent*100)}_CRE_groups_score_boxplot.png")
        )
