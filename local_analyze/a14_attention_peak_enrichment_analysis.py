import os
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import pyBigWig
import seaborn as sns
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed

def extract_signal_for_cre(df, bigwig_path, chrom_col='chrom', start_col='start', end_col='end'):
    bw = pyBigWig.open(bigwig_path)
    signals = []
    for idx, row in df.iterrows():
        chrom = str(row[chrom_col])
        start = int(row[start_col])
        end = int(row[end_col])
        try:
            values = bw.values(chrom, start, end, numpy=True)
            signal = np.nanmean(values) if values is not None and len(values) > 0 else np.nan
        except Exception as e:
            print(f"[!] Error fetching {chrom}:{start}-{end} -> {e}")
            signal = np.nan
        signals.append(signal)
    bw.close()
    df['H3K27ac_signal'] = signals
    return df

def plot_signal_vs_attn_per_gene(df, attn_col='attn_score', signal_col='H3K27ac_signal',
                                 gene_col='gene_name', signal_name='H3K27ac', save_dir=None):
    df_clean = df.dropna(subset=[attn_col, signal_col, gene_col])
    if df_clean.empty:
        print(f"[!] {signal_name}: 无可视化数据，跳过。")
        return

    gene_list = df_clean[gene_col].unique()
    pearson_list = []
    combined_for_global = []

    for gene in gene_list:
        gene_df = df_clean[df_clean[gene_col] == gene]
        if gene_df.empty or gene_df[attn_col].nunique() <= 1 or gene_df[signal_col].nunique() <= 1:
            continue

        pearson_corr, pearson_p = pearsonr(gene_df[attn_col], gene_df[signal_col])

        if pearson_p >= 0.01:
            continue

        pearson_list.append(pearson_corr)
        combined_for_global.append(gene_df)

        print(f"[{signal_name}] {gene}: N={len(gene_df)}, Pearson r={pearson_corr:.3f}, p={pearson_p:.3e}")

        plt.figure(figsize=(5, 4))
        sns.scatterplot(
            x=attn_col,
            y=signal_col,
            data=gene_df,
            s=15,
            alpha=0.6
        )
        sns.regplot(
            x=attn_col,
            y=signal_col,
            data=gene_df,
            scatter=False,
            color='red',
            line_kws={'lw': 1}
        )
        plt.title(f"{signal_name} | {gene}\nPearson r={pearson_corr:.2f}, p={pearson_p:.1e}")
        plt.xlabel("Attention Score")
        plt.ylabel(f"{signal_name} bigWig Signal")
        plt.tight_layout()

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"{signal_name}_{gene}_signal_vs_attn.png")
            plt.savefig(save_path, dpi=300)
            print(f"[✓] Saved: {save_path}")
        else:
            plt.show()
        plt.close()

    if pearson_list:
        print(f"\n[{signal_name}] 平均 Pearson r (p<0.01): {np.nanmean(pearson_list):.3f}")
    else:
        print(f"\n[{signal_name}] 无 p<0.01 的基因")

    if combined_for_global:
        combined_df = pd.concat(combined_for_global, ignore_index=True)
        global_pearson_r, global_pearson_p = pearsonr(combined_df[attn_col], combined_df[signal_col])
        print(f"\n[{signal_name}] 合并所有 p<0.01 基因后 Pearson r={global_pearson_r:.3f}, p={global_pearson_p:.3e}")

        plt.figure(figsize=(5, 4))
        sns.scatterplot(
            x=attn_col,
            y=signal_col,
            data=combined_df,
            s=10,
            alpha=0.5
        )
        sns.regplot(
            x=attn_col,
            y=signal_col,
            data=combined_df,
            scatter=False,
            color='red',
            line_kws={'lw': 1}
        )
        plt.title(f"{signal_name} (All p<0.01 Genes)\nPearson r={global_pearson_r:.2f}, p={global_pearson_p:.1e}")
        plt.xlabel("Attention Score")
        plt.ylabel(f"{signal_name} bigWig Signal")
        plt.tight_layout()

        if save_dir is not None:
            save_path = os.path.join(save_dir, f"{signal_name}_ALL_p_lt_0.01_signal_vs_attn.png")
            plt.savefig(save_path, dpi=300)
            print(f"[✓] Saved combined plot: {save_path}")
        else:
            plt.show()
        plt.close()
    else:
        print(f"[{signal_name}] 无合并可视化数据")

def process_chromosome(chrom, score_dir, bigwig_path):
    print(f"处理{chrom}...")
    csv_path = os.path.join(score_dir, f"{chrom}_processed_with_scores.csv")
    if not os.path.exists(csv_path):
        print(f"[!] Missing {csv_path}, skipped.")
        return None
    df = pd.read_csv(csv_path)
    if df.empty:
        print(f"[!] Empty {csv_path}, skipped.")
        return None
    df = extract_signal_for_cre(df, bigwig_path)
    return df

def main():
    score_dir = "./inputs/output/GM12878/up_down_CRE/cre_with_score"
    bigwig_path = "./inputs/output/GM12878/analyze/epi_signal/H3K27ac.bigWig"
    save_dir = "./inputs/output/GM12878/plots/H3K27ac_attention_vs_bigwig_per_gene"

    # chromosomes = [f"chr{i}" for i in range(1, 23)] + ['chrX']
    chromosomes = ["chr1"]
    all_dfs = []

    # 使用多进程处理每条染色体
    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(process_chromosome, chrom, score_dir, bigwig_path): chrom for chrom in chromosomes}
        for future in as_completed(futures):
            chrom = futures[future]
            try:
                result = future.result()
                if result is not None:
                    all_dfs.append(result)
            except Exception as e:
                print(f"[!] Error processing {chrom}: {e}")

    if not all_dfs:
        print("[!] 无有效数据，结束。")
        return

    combined_df = pd.concat(all_dfs, ignore_index=True)

    plot_signal_vs_attn_per_gene(
        combined_df,
        attn_col='attn_score',
        signal_col='H3K27ac_signal',
        gene_col='gene_name',
        signal_name='H3K27ac',
        save_dir=save_dir
    )

if __name__ == "__main__":
    main()
