import os
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
from pybedtools import BedTool
import pyBigWig

def extract_tf_signal_for_cre(df, bigwig_path, chrom_col='chrom', start_col='start', end_col='end'):
    '''从bigwig文件中提取CRE区域的TF信号'''
    bw =pyBigWig.open(bigwig_path)
    signal_list = []
    for idx, row in df.iterrows():
        chrom = str(row[chrom_col])
        start = int(row[start_col])
        end = int(row[end_col])

        try:
            values = bw.values(chrom, start, end, numpy=True)
            signal = np.nan if (values is None or len(values) == 0) else np.nanmean(values)
        except Exception as e:
            print(f"Error fetching {chrom}:{start}-{end} -> {e}")
            signal = np.nan

        signal_list.append(signal)
    bw.close()
    df['tf_signal'] = signal_list
    return df

def calculate_correlation_metrics(df, attn_col='attn_score', signal_col='tf_signal', gene_col='gene_id', p_threshold=0.05):
    # 计算每个基因的相关系数指标
    df_clean = df.dropna(subset=[attn_col, signal_col, gene_col])
    if df_clean.empty:
        return pd.DataFrame()
    results = []
    total_genes = 0
    significant_genes = 0
    gene_dfs = {}  # 用字典保存每个基因的DataFrame

    for gene in df_clean[gene_col].unique():
        gene_df = df_clean[df_clean[gene_col] == gene]
        if len(gene_df) < 5: # 至少需要5个点才能计算相关性
            continue
        # 计算Pearson相关系数
        pearson_corr, pearson_p = pearsonr(gene_df[attn_col], gene_df[signal_col])

        # 计算Spearman相关系数
        spearman_corr, spearman_p = spearmanr(gene_df[attn_col], gene_df[signal_col])

        # 总基因数
        total_genes += 1

        if spearman_p >= 0.01 or spearman_corr <= 0:
            continue
        # 满足条件的基因数量
        significant_genes += 1

        gene_name = gene_df['gene_name'].iloc[0] if 'gene_name' in gene_df else 'unknown'

        print(
            f"gene{gene}:Pearson corr:{pearson_corr}({pearson_p}),Spearman_corr:{spearman_corr}({spearman_p}),n_cre:{len(gene_df)}")
        # 将每个基因的gene_df保存到字典中，键是gene_id

        gene_dfs[gene] = gene_df

        results.append({
            'gene_id':gene,
            'gene_name': gene_name,
            'n_cre': len(gene_df),
            'spearman_r': spearman_corr,
            'spearman_p': spearman_p,
        })

    print(f"\nTotal genes processed: {total_genes}")
    print(f"Genes with Spearman p < 0.01 and Spearman r > 0: {significant_genes}")

    return pd.DataFrame(results), gene_dfs

def get_tfs_targets(tf_targets_path, selected_tfs):
    df = pd.read_csv(tf_targets_path, sep='\t')
    df = df[df['TF'].isin(selected_tfs)]
    return {tf: set(df[df['TF'] == tf]['Target_gene_id']) for tf in selected_tfs}

def filter_cre_overlap_tf_peak(df, tf_peak_bed):
    # 筛选与TF ChIP-seq峰重叠的CRE区域
    cre_bed = BedTool.from_dataframe(df[['chrom', 'start', 'end', 'gene_id']])
    peak_bed = BedTool(tf_peak_bed)
    overlap = cre_bed.intersect(peak_bed, wa=True, u=True, f=0.8)

    if len(overlap) == 0:
        return pd.DataFrame()

    overlap_df = overlap.to_dataframe(names=['chrom', 'start', 'end', 'gene_id'])
    return pd.merge(df, overlap_df, on=['chrom', 'start', 'end', 'gene_id'], how="inner")

def process_cell_line(cell_line, selected_tfs, chromosomes):
    score_dir = f"./work/output/analyze/in_same_tad_result/{cell_line}"
    tf_targets_path = "./work/data/TF/filtered_TF_target_combined.txt"
    tf_bigwig_dir = f"./work/data/TF/{cell_line}"
    tf_peak_dir = f"./work/data/TF/{cell_line}"
    output_dir = f"./work/output/analyze/TF_result/{cell_line}"
    os.makedirs(output_dir, exist_ok=True)

    tf_targets_dict = get_tfs_targets(tf_targets_path, selected_tfs)
    # 存储所有TF的结果
    all_results = []
    # 用于存储所有基因的数据
    all_significant_gene_data = []

    for tf in selected_tfs:
        print(f"\n========== 开始分析 TF: {tf} ==========")

        tf_bigwig_path = os.path.join(tf_bigwig_dir, f"{tf}.bigWig")
        tf_peak_path = os.path.join(tf_peak_dir, f"{tf}.bed")
        if not os.path.exists(tf_bigwig_path):
            print(f"{tf_bigwig_path} 不存在，跳过")
            continue
        if not os.path.join(tf_peak_path):
            print(f"{tf_peak_path} 不存在，跳过")
            continue

        all_chrom_data = []
        targets = tf_targets_dict.get(tf, set())
        print(len(targets))

        for chrom in chromosomes:
            csv_path = os.path.join(score_dir, f"{cell_line}_{chrom}_processed_results.csv")
            if not os.path.exists(csv_path):
                print(f"跳过 {chrom} (文件不存在)")
                continue
            df = pd.read_csv(csv_path)
            # df = df[df['in_same_tad_0.5']]
            df = df[df['gene_id'].isin(targets)]
            if df.empty:
                print(f"{chrom}: 无靶基因CRE，跳过")
                continue
            # 筛选与TF峰重叠的CRE
            df_overlap = filter_cre_overlap_tf_peak(df, tf_peak_path)
            print(f"{chrom}:找到{len(df_overlap)} 个重叠CRE (共 {len(df)} 个候选)")

            if df_overlap.empty:
                continue
            # 提取TF信号
            df_overlap = extract_tf_signal_for_cre(df_overlap, tf_bigwig_path)
            all_chrom_data.append(df_overlap)

        if not all_chrom_data:
            print(f"[!] TF {tf} 无有效数据，跳过")
            continue
        # 合并所有染色体数据
        combined_df = pd.concat(all_chrom_data, ignore_index=True)
        print(f"合并数据: 共 {len(combined_df)} 个CRE, 涉及 {combined_df['gene_id'].nunique()} 个基因")

        # 计算相关性指标
        correlation_results, gene_dfs = calculate_correlation_metrics(
            combined_df,
            attn_col="attn_score",
            signal_col='tf_signal',
            gene_col='gene_id'
        )
        if correlation_results.empty:
            print(f"TF {tf} 无有效相关性计算结果")
            continue

        # 添加TF信息并保存
        correlation_results['TF'] = tf
        all_results.append(correlation_results)

        for gene_id, gene_df in gene_dfs.items():
            gene_df['TF'] = tf
            all_significant_gene_data.append(gene_df)

    if all_significant_gene_data:
        final_gene_df = pd.concat(all_significant_gene_data, ignore_index=True)
        final_gene_df.to_csv(os.path.join(output_dir, f"{cell_line}_ALL_genes_with_TF.csv"), index=False)
        print(f"所有基因数据已保存到: {os.path.join(output_dir, f'{cell_line}_ALL_genes_with_TF.csv')}")

    # 保存合并后的所有TF结果
    if all_results:
        final_results = pd.concat(all_results, ignore_index=True)
        final_output_path = os.path.join(output_dir, f"{cell_line}_ALL_TF_correlation_metrics.csv")
        final_results.to_csv(final_output_path, index=False)
        print(f"\n 所有TF结果已合并保存到: {final_output_path}")



if __name__=="__main__":
    # 每个细胞系和对应的转录因子列表映射
    cell_line_to_tfs = {
        "GM12878":['BATF','CTCF', 'CUX1', 'E2F4', 'EBF1', 'ELF1', 'ETS1', 'FOXK2', 'FOXM1', 'GABPA',
                    'IRF3', 'IRF4', 'KLF5', 'MYB', 'NRF1', 'PAX5', 'STAT1', 'USF1', 'YY1', 'ZBTB33', 'ZEB1'],
        'HepG2':['CTCF', 'E2F1', 'E2F4', 'ELF1', 'ELF3', 'ETS1', 'ETV4', 'FOXA1', 'FOXK1', 'FOXK2', 'FOXM1', 'FOXP1', 'GABPA', 'HINFP',
                'HLF', 'IRF1', 'IRF2', 'IRF3', 'KLF6', 'MNT', 'NFE2L2', 'NFIL3', 'NPAS2', 'NRF1', 'PBX2', 'STAT6', 'TEAD1', 'TEAD4', 'TFDP1',
                 'TFE3', 'USF1', 'YY1', 'ZBTB33', 'ZEB1', 'ZFX', 'ZKSCAN1', 'ZNF382',],
        'K562':['CLOCK','CREB5','CTCF','CUX1','E2F1','E2F3','E2F4','E2F6','E2F7','ELF1',
                'ETS1','ETV1','FOXA1','FOXK2','FOXM1','FOXP1','GABPA','HINFP','IRF1','IRF2',
                'KLF1','KLF10','KLF6','LEF1','MNT','NRF1','PBX2','RUNX1','STAT6','TEAD1',
                 'TEAD4','TFDP1','TFE3','USF1','YY1','ZBTB33','ZEB2','ZFX','ZKSCAN1','ZNF148'],
        'HCT116':['CTCF', 'ELF1', 'TEAD4', 'USF1', 'YY1', 'ZBTB33', 'ZFX',],
        'HeLaS3':['CTCF', 'E2F1', 'E2F4', 'E2F6', 'GABPA', 'IRF3', 'NFE2L2', 'NRF1', 'PRDM1', 'ZKSCAN1']
    }
    chromosomes = [f"chr{i}" for i in range(1, 23)]

    for cell_line, selected_tfs in cell_line_to_tfs.items():
        print(f"Processing {cell_line} with selected TFs:{','.join(selected_tfs)}...")
        process_cell_line(cell_line, selected_tfs, chromosomes)
        print(f"{cell_line} has finished!")
