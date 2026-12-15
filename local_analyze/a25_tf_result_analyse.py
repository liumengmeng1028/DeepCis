import pandas as pd
from scipy.stats import chi2_contingency
from scipy.stats import fisher_exact

# htf_target_df = pd.read_csv('./work/data/TF/filtered_TF_target_htf_combined.txt', sep='\t')
# trrust_target_df = pd.read_csv('./work/data/TF/filtered_TF_target_trrust_combined.txt',sep='\t')
# common_target_df = pd.read_csv('./work/data/TF/filtered_TF_target_commoned.txt',sep='\t')
# intersect_TF = set(htf_target_df['TF'].unique()) & set(trrust_target_df['TF'].unique())
# print(len(intersect_TF))
# print(len(set(htf_target_df['TF'].unique())))
# print(len(set(trrust_target_df['TF'].unique())))
#
# missing_htf = set(htf_target_df['TF'].unique()) - intersect_TF
# missing_trrust = set(trrust_target_df['TF'].unique()) - intersect_TF
# print("missing_htf:", missing_htf)
# print("missing_trrust", missing_trrust)

cell_lines = ['GM12878', 'HepG2', 'HeLaS3', 'HCT116', 'K562']
all_TF = []

for cell_line in cell_lines:
    tf_enrich_df = pd.read_csv(f'./work/output/analyze/TF_result/{cell_line}/{cell_line}_tf_peak_enrichment_stats.csv')
    # 统计显著的转录因子
    frac_list = [0.1, 0.15, 0.2, 0.25, 0.3]
    for frac in frac_list:
        # print(f"过滤前总数量：{len(tf_enrich_df)}")
        tf_enrich_df = tf_enrich_df[tf_enrich_df[f'high_false_top{frac}'] >= 540]
        # print(f"过滤后总数量：{len(tf_enrich_df)}")
        # significant_tf = tf_enrich_df[tf_enrich_df[f'p_value_top{frac}'] <= 0.05]
        # print(f"比例为{frac}时:显著的TF数量为：{len(significant_tf)}")

        total_high_true = tf_enrich_df[f'high_true_top{frac}'].sum()
        total_high_false = tf_enrich_df[f'high_false_top{frac}'].sum()
        total_background_true = tf_enrich_df[f'background_true_top{frac}'].sum()
        total_background_false = tf_enrich_df[f'background_false_top{frac}'].sum()
        # 打印总和
        print(
            f"{cell_line}总和：\nHigh True: {total_high_true}\nHigh False: {total_high_false}\nBackground True: {total_background_true}\nBackground False: {total_background_false}")
        # 创建一个 2x2 列联表
        contingency_table = [
            [total_high_true, total_high_false],  # High组 (TF+ 和 TF-)
            [total_background_true, total_background_false]  # Background组 (TF+ 和 TF-)
        ]
        #
        # # 进行卡方检验
        # chi2, p_value, dof, expected = chi2_contingency(contingency_table)
        #
        # # 输出卡方检验的结果
        # print(f"卡方检验 p 值: {p_value}")
        # print(f"期望值: \n{expected}")

        # 进行Fisher精确检验
        odds_ratio, p_value = fisher_exact(contingency_table)

        # 输出Fisher精确检验结果
        print(f"{cell_line} {frac} Fisher精确检验 p值: {p_value}")
        print(f"{cell_line } {frac} Odds ratio: {odds_ratio}")
