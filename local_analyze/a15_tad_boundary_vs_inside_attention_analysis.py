import os
import pandas as pd
import numpy as np
from pybedtools import BedTool
from scipy.stats import ttest_rel, wilcoxon
import seaborn as sns
import matplotlib.pyplot as plt

def tag_cre_tad_location(df, tad_domain_bed, tad_boundary_bed, flank=0):
    cre_bed = BedTool.from_dataframe(df[['chrom', 'start', 'end', 'gene_name']])
    tad_bed = BedTool(tad_domain_bed)
    boundary_bed = BedTool(tad_boundary_bed).slop(b=flank, genome='hg38')

    # 标记是否在 TAD 内部
    overlap_inside = cre_bed.intersect(tad_bed, wa=True, u=True, f=1)
    df['TAD_inside'] = 0
    if len(overlap_inside) > 0:
        inside_df = overlap_inside.to_dataframe(names=['chrom', 'start', 'end', 'gene_name'])
        df_idxed = df.set_index(['chrom', 'start', 'end', 'gene_name'])
        idx = df_idxed.index.intersection(
            inside_df.set_index(['chrom', 'start', 'end', 'gene_name']).index
        )
        df_idxed.loc[idx, 'TAD_inside'] = 1
        df = df_idxed.reset_index()

    # 标记是否在 TAD 边界
    overlap_boundary = cre_bed.intersect(boundary_bed, wa=True, u=True, f=1)
    df['TAD_boundary'] = 0
    if len(overlap_boundary) > 0:
        boundary_df = overlap_boundary.to_dataframe(names=['chrom', 'start', 'end', 'gene_name'])
        df_idxed = df.set_index(['chrom', 'start', 'end', 'gene_name'])
        idx = df_idxed.index.intersection(
            boundary_df.set_index(['chrom', 'start', 'end', 'gene_name']).index
        )
        df_idxed.loc[idx, 'TAD_boundary'] = 1
        df = df_idxed.reset_index()

    return df

def plot_top10_percent_barplot(stat_df, save_dir):
    plt.figure(figsize=(10, 5))

    # 按照 inside_ratio 降序排列以便对齐
    stat_df_sorted = stat_df.sort_values('inside_ratio', ascending=False).reset_index(drop=True)

    x = np.arange(len(stat_df_sorted))
    width = 0.4

    plt.bar(x - width/2, stat_df_sorted['inside_ratio'], width, label='Inside TAD', color='steelblue')
    plt.bar(x + width/2, stat_df_sorted['boundary_ratio'], width, label='Boundary', color='salmon')

    # 可选加连线（视觉展示同一基因差值）
    for i in x:
        plt.plot([i - width/2, i + width/2],
                 [stat_df_sorted.loc[i, 'inside_ratio'], stat_df_sorted.loc[i, 'boundary_ratio']],
                 color='gray', alpha=0.3)

    plt.xlabel('Genes (sorted by Inside Ratio)')
    plt.ylabel('Top10% CRE Proportion')
    plt.title('Top10% CRE in TAD Inside vs Boundary per Gene')
    plt.legend()
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'top10_percent_CRE_TAD_location_barplot.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[✓] 条形图已保存：{save_path}")

def plot_top10_percent_scatter(stat_df, save_dir):
    plt.figure(figsize=(5, 5))
    sns.scatterplot(
        x='inside_ratio',
        y='boundary_ratio',
        data=stat_df,
        alpha=0.6
    )
    plt.plot([0, 1], [0, 1], ls='--', color='gray')  # y=x reference

    plt.xlabel('Top10% CRE Inside TAD Ratio')
    plt.ylabel('Top10% CRE Boundary Ratio')
    plt.title('Top10% CRE Boundary vs Inside TAD per Gene')
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'top10_percent_CRE_TAD_location_scatter.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[✓] 散点图已保存：{save_path}")

def analyze_top10_percent_tad_location(df, save_dir):
    gene_stats = []

    for gene, gene_df in df.groupby('gene_name'):
        gene_df_sorted = gene_df.sort_values('attn_score', ascending=False)
        n_top = max(1, int(round(0.1 * len(gene_df_sorted))))
        top_df = gene_df_sorted.head(n_top)

        n_top = len(top_df)
        n_boundary = top_df['TAD_boundary'].sum()
        n_inside = top_df['TAD_inside'].sum()

        gene_stats.append({
            'gene_name': gene,
            'n_top': n_top,
            'boundary_count': n_boundary,
            'inside_count': n_inside,
            'boundary_ratio': n_boundary / n_top if n_top > 0 else np.nan,
            'inside_ratio': n_inside / n_top if n_top > 0 else np.nan,
        })

    stat_df = pd.DataFrame(gene_stats)
    print(stat_df.describe())

    boundary_ratios = stat_df['boundary_ratio']
    inside_ratios = stat_df['inside_ratio']

    valid_idx = (~boundary_ratios.isna()) & (~inside_ratios.isna())
    boundary_clean = boundary_ratios[valid_idx]
    inside_clean = inside_ratios[valid_idx]

    print(f"\n[INFO] 共 {len(boundary_clean)} 个基因用于统计检验")

    if len(boundary_clean) > 0:
        t_stat, t_p = ttest_rel(boundary_clean, inside_clean)
        try:
            w_stat, w_p = wilcoxon(boundary_clean, inside_clean, alternative='two-sided')
        except ValueError as e:
            print(f"[!] Wilcoxon 检验报错（可能因为所有差值为零）：{e}")
            w_stat, w_p = np.nan, np.nan

        print(f"\n[统计检验结果]:")
        print(f"    配对 t-test: p = {t_p:.3e}, t-stat = {t_stat:.3f}")
        print(f"    Wilcoxon:    p = {w_p:.3e}, W-stat = {w_stat}")

        print(f"\n[均值]:")
        print(f"    平均 boundary_ratio: {boundary_clean.mean():.4f}")
        print(f"    平均 inside_ratio:   {inside_clean.mean():.4f}")

    else:
        print("[!] 没有可用于统计检验的数据")

    # =============== 可视化 ===============
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(6, 5))
    plot_df = pd.melt(stat_df, id_vars='gene_name', value_vars=['boundary_ratio', 'inside_ratio'],
                      var_name='Location', value_name='Top10% CRE Proportion')
    plot_df['Location'] = plot_df['Location'].map({'boundary_ratio': 'Boundary', 'inside_ratio': 'Inside TAD'})

    sns.violinplot(data=plot_df, x='Location', y='Top10% CRE Proportion', inner=None, palette='Set2', cut=0)
    sns.boxplot(data=plot_df, x='Location', y='Top10% CRE Proportion', width=0.2, showcaps=True,
                boxprops={'facecolor': 'none'}, medianprops={'color': 'k'}, showfliers=False)
    plt.title('Top10% CRE Proportion in Boundary vs Inside TAD')
    plt.tight_layout()

    save_path = os.path.join(save_dir, 'top10_percent_CRE_TAD_location_violinplot.png')
    plt.savefig(save_path, dpi=300)
    print(f"[✓] 图已保存：{save_path}")
    plot_top10_percent_barplot(stat_df, save_dir)
    plot_top10_percent_scatter(stat_df, save_dir)
    plt.close()


def main():
    score_dir = "./inputs/output/GM12878/up_down_CRE/cre_with_score"
    tad_domain_bed = "./inputs/output/GM12878/analyze/tad/GM12878_TAD_domains.bed"
    tad_boundary_bed = "./inputs/output/GM12878/analyze/tad/GM12878_TAD_boundaries.bed"
    save_dir = "./inputs/output/GM12878/plots/TAD_top10_percent_analysis"

    # chromosomes = [f"chr{i}" for i in range(1, 23)] + ['chrX']
    chromosomes = ['chr1']
    all_df = []

    for chrom in chromosomes:
        csv_path = os.path.join(score_dir, f"{chrom}_processed_with_scores.csv")
        if not os.path.exists(csv_path):
            print(f"[!] {csv_path} 不存在，跳过 {chrom}")
            continue
        print(f"[*] 加载 {chrom} ...")
        df = pd.read_csv(csv_path)
        if df.empty:
            continue

        df = tag_cre_tad_location(df, tad_domain_bed, tad_boundary_bed, flank=0)
        all_df.append(df)

    if not all_df:
        print("[!] 无有效数据，结束。")
        return

    combined_df = pd.concat(all_df, ignore_index=True)
    analyze_top10_percent_tad_location(combined_df, save_dir)
    print("[✓] 全部完成。")

if __name__ == "__main__":
    main()
