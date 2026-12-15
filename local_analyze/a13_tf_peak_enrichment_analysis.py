import pandas as pd
import numpy as np
import os
import pybedtools
from scipy.stats import fisher_exact
from multiprocessing import Pool, cpu_count

def setup_temp_dir():
    tmp_dir = "./work/temp/"
    os.makedirs(tmp_dir, exist_ok=True)
    os.environ['TMPDIR'] = tmp_dir
    pybedtools.helpers.set_tempdir(tmp_dir)
def assign_top_bottom_groups(df, group_col='gene_id', score_col='attn_score', top_frac=0.1, bottom_frac=0.1):
    def label_group(sub_df):
        n = len(sub_df)
        if n == 0:
            return pd.Series([], dtype=object, index=sub_df.index)
        top_n = max(1, int(np.ceil(n * top_frac)))
        bottom_n = max(1, int(np.ceil(n * bottom_frac)))
        sub_df_sorted = sub_df.sort_values(score_col, ascending=False)
        labels = pd.Series(['mid'] * n, index=sub_df_sorted.index)
        labels.iloc[:top_n] = 'high'
        labels.iloc[-bottom_n:] = 'low'
        # 返回与原索引对应
        return labels.loc[sub_df.index]

    if df.empty:
        df['score_group'] = []
    else:
        # 使用 transform 替代 apply，保证输出 Series 与 df 对齐
        df['score_group'] = df.groupby(group_col, group_keys=False)[score_col].transform(
            lambda x: label_group(df.loc[x.index, [group_col, score_col]])
        )
    return df


def df_to_bedtool(df, chrom_col='chrom', start_col='start', end_col='end'):
    if df.empty:
        # 返回空 BedTool 防止报错
        return pybedtools.BedTool('')
    bed_df = df[[chrom_col, start_col, end_col]].copy()
    bed_df[chrom_col] = bed_df[chrom_col].astype(str)
    return pybedtools.BedTool.from_dataframe(bed_df)

# 高分调控元件是否更可能是转录因子的结合位点，
'''
查询区域：是模型识别出的调控元件
参考区域：是TFChIP-seq峰，即转录因子结合的区域。
'''
def get_overlap_set(query_df, ref_bed_path, overlap_fraction=0):
    query_bed = df_to_bedtool(query_df)
    ref_bed = pybedtools.BedTool(ref_bed_path)
    if len(query_bed) == 0 or len(ref_bed) == 0:
        return set()
    overlap = query_bed.intersect(ref_bed, wa=True, u=True, f=overlap_fraction)  # 同一个查询区间即使和多个参考区间重叠，也只会返回一次
    return set((iv.chrom, iv.start, iv.end) for iv in overlap)

def mark_overlap(df, overlap_set):
    if df.empty or len(overlap_set) == 0:
        return pd.Series(False, index=df.index, name='TF_overlap')
    mask = df.apply(lambda r: (str(r['chrom']), int(r['start']), int(r['end'])) in overlap_set, axis=1)
    mask.name = 'TF_overlap'
    return mask


def get_tfs_targets(tf_targets_path, selected_tfs):
    target_df = pd.read_csv(tf_targets_path, sep='\t')
    target_df['TF'] = target_df['TF'].str.strip().str.upper()
    selected_tfs = [tf.strip().upper() for tf in selected_tfs]
    tf_targets = (
        target_df[target_df['TF'].isin(selected_tfs)]
        .groupby('TF')['Target_gene_id']
        .agg(lambda x: ','.join(sorted(set(x.astype(str).str.strip()))))
        .to_dict()
    )

    # 补充没有靶基因的TF（空字符串）
    return {tf: set(tf_targets.get(tf, '').split(',')) if tf in tf_targets else set()
            for tf in selected_tfs}

def calc_enrichment(high_df, background_df, col='TF_overlap', pseudocount=1e-9):
    """Fisher 精确检验 + fold-change for high-scoring vs. overall elements"""
    a = int(high_df[col].sum()) # High-scoring elements with TF overlap
    b = len(high_df) - a        # High-scoring elements without TF overlap
    c = int(background_df[col].sum()) # Overall elements with TF overlap
    d = len(background_df) - c       # Overall elements without TF overlap

    table = [[a, b],
             [c, d]]

    # Ensure c+d is not zero to avoid division by zero in fold_change calculation
    if (c + d) == 0:
        # Handle the case where there are no overall elements, or no elements with TF overlap
        # This implies no meaningful comparison can be made
        return {
            'high_true': a, 'high_false': b,
            'background_true':  c, 'background_false': d,
            'high_prop': 0.0,
            'background_prop':  0.0,
            'fold_change': np.inf, # Or some other indicator like NaN
            'odds_ratio': np.nan,
            'p_value': np.nan
        }

    odds_ratio, p = fisher_exact(table, alternative='greater')

    high_prop = a / len(high_df) if len(high_df) else 0.0
    background_prop = c / len(background_df) if len(background_df) else 0.0
    fold_change = (high_prop + pseudocount) / (background_prop + pseudocount) if (background_prop + pseudocount) else np.inf

    return {
        'high_true': a, 'high_false': b,
        'background_true':  c, 'background_false': d,
        'high_prop': high_prop,
        'background_prop':  background_prop,
        'fold_change': fold_change,
        'odds_ratio': odds_ratio,
        'p_value': p
    }

def run_analysis(score_dir, tf_peak_dir, selected_tfs, chromosomes, fracs=[(0.1, 0.1)], cell_line="HepG2"):
    tf_targets_path = "./work/data/TF/TF_target_merged_htf_trrust_chipAtlas_unique.txt"
    print(f"\n{'=' * 50}\n开始分析细胞系: {cell_line}\n{'=' * 50}")
    tf_target_dict = get_tfs_targets(tf_targets_path, selected_tfs)
    # 用于保存所有 TF 和靶基因的列表
    tf_target_gene_list = []
    stats_dict ={}  # 改为字典存储，键为TF名，值为所有frac的结果集合

    for tf in selected_tfs:
        print(f"\n{'='*30}\n 正在处理 TF: {tf} ({selected_tfs.index(tf)+1}/{len(selected_tfs)})\n{'='*30}")
        tf_peak_path = os.path.join(tf_peak_dir, f"{tf}.bed")
        if not os.path.exists(tf_peak_path):
            print(f"[!] {tf_peak_path} 不存在，跳过")
            continue
        # 初始化当前TF的记录（包含所有frac字段）
        tf_record = {'TF': tf}
        all_target_genes = set()
        total_cre_counts = []  # 记录各染色体靶基因相关CRE数量

        # 遍历每对 (top_frac, bottom_frac)
        for top_frac, bottom_frac in fracs:
            print(f"\n======== 使用 top_frac={top_frac} 和 bottom_frac={bottom_frac} ========")
            all_df_current_frac =[]
            targets = tf_target_dict.get(tf, set())

            for chrom in chromosomes:
                csv_path = os.path.join(score_dir, f"{cell_line}_{chrom}_processed_results.csv")
                if not os.path.exists(csv_path):
                    continue
                df =pd.read_csv(csv_path)
                # original_count = len(df)
                df = df[df['gene_id'].isin(targets)]
                filtered_count = len(df)
                total_cre_counts.append(filtered_count)

                if not df.empty:
                    df = assign_top_bottom_groups(df, group_col='gene_id', score_col='attn_score',
                                                  top_frac=top_frac, bottom_frac=bottom_frac)
                    all_df_current_frac.append(df)
            if not all_df_current_frac:
                continue

            combined_df = pd.concat(all_df_current_frac, ignore_index=True)
            all_target_genes.update(combined_df['gene_id'].unique())
            # 分组统计
            high_df = combined_df[combined_df['score_group'] == 'high'].copy()
            background_df = combined_df[combined_df['score_group'] == 'low'].copy()

            # 计算重叠和统计
            high_overlap = get_overlap_set(high_df, tf_peak_path, overlap_fraction=0.5)
            overall_overlap = get_overlap_set(background_df, tf_peak_path, overlap_fraction=0.5)
            high_df['TF_overlap'] = mark_overlap(high_df, high_overlap)
            background_df['TF_overlap'] = mark_overlap(background_df, overall_overlap)
            res = calc_enrichment(high_df, background_df)
            print(f"""\n {tf} 富集结果 (top{top_frac}):
                    High组 TF+:{res['high_true']}/{len(high_df)} ({res['high_prop']:.1%})
                    Low组 TF+:{res['background_true']}/{len(background_df)} ({res['background_prop']:.1%})
                    Fold-change: {res['fold_change']:.2f} (p={res['p_value']:.3e})""")

            # 为当前frac添加后缀到列名
            suffix = f"_top{top_frac}"
            tf_record.update({
                f"high_true{suffix}": res['high_true'],
                f'high_false{suffix}': res['high_false'],
                f'background_true{suffix}': res['background_true'],
                f'background_false{suffix}': res['background_false'],
                f'high_prop{suffix}': res['high_prop'],
                f'background_prop{suffix}': res['background_prop'],
                f'fold_change{suffix}': res['fold_change'],
                f'odds_ratio{suffix}': res['odds_ratio'],
                f'p_value{suffix}': res['p_value'],
                f'n_high{suffix}': len(high_df),
                f'n_background{suffix}': len(background_df)
            })
        if len(tf_record) > 1:
            stats_dict[tf] = tf_record
            clean_genes = {g for gene in all_target_genes for g in str(gene).split(',') if g.strip()}
            tf_target_gene_list.append([tf, ','.join(sorted(clean_genes))])
            print(f"\n TF {tf} 已完成所有分析 (总CRE数: {sum(total_cre_counts)})")
        else:
            print(f"\n TF {tf} 无有效数据，跳过保存")

    # 保存结果文件
    print("\n" + "=" * 50)
    print("正在保存结果文件...")

    tf_target_gene_df = pd.DataFrame(tf_target_gene_list, columns=['TF', 'Target_gene_id'])
    tf_target_path = f'./work/output/analyze/TF_result/db3_{cell_line}_tf_target_genes.csv'
    tf_target_gene_df.to_csv(tf_target_path, index=False)
    print(f"✔ 靶基因关系表已保存 → {tf_target_path} (共 {len(tf_target_gene_df)} 个TF)")

    stats_df = pd.DataFrame(stats_dict.values())
    stats_path = f'./work/output/analyze/TF_result/db3_{cell_line}_tf_peak_enrichment_stats.csv'
    stats_df.to_csv(stats_path, index=False)
    print(f"✔ 富集统计结果已保存 → {stats_path} (共 {len(stats_df)} 个有效TF)")

    print("\n" + "=" * 50)
    print(f"细胞系 {cell_line} 分析完成！")
    print("=" * 50 + "\n")

if __name__ == "__main__":
    setup_temp_dir()
    cell_lines = ["GM12878", "HepG2", "HCT116", "HeLaS3", 'K562']
    # cell_lines = ["HeLaS3", 'K562']
    selected_tfs = ["BATF", "CLOCK", "CREB5", "CTCF", "CUX1", "E2F1", "E2F3", "E2F4",
                    "E2F6", "E2F7", "EBF1", "ELF1", "ELF3", "ETS1", "ETV1", "ETV4",
                    "FOXA1", "FOXK1", "FOXK2", "FOXM1", "FOXP1", "GABPA", "HINFP",
                    "HLF", "IRF1", "IRF2", "IRF3", "IRF4", "KLF1", "KLF10", "KLF5",
                    "KLF6", "LEF1", "MITF", "MNT", "MYB", "NFE2L2", "NFIL3", "NPAS2",
                    "NRF1", "PAX5", "PBX2", "PRDM1", "RUNX1", "STAT1", "STAT6", "TEAD1", "TEAD4",
                    "TFDP1", "TFE3", "USF1", "YY1", "ZBTB33", "ZEB1", "ZEB2", "ZFX", "ZKSCAN1", "ZNF148", "ZNF382"]
    chromosomes = [f"chr{i}" for i in range(1, 23)]

    # 定义 top_frac 和 bottom_frac 作为一对一的比例
    # fracs = [(0.1, 0.1), (0.15, 0.15), (0.2, 0.2), (0.25, 0.25), (0.3, 0.3)]  # 每个元组对应一个 top_frac 和 bottom_frac 的组合
    fracs = [(0.1, 0.1)]

    for cell_line in cell_lines:
        score_dir = f"./work/output/analyze/in_same_tad_result/{cell_line}"
        tf_peak_dir = f"./work/data/TF/{cell_line}"
        run_analysis(score_dir, tf_peak_dir, selected_tfs, chromosomes, fracs, cell_line)
