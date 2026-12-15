import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

input_dir = "./inputs/output/GM12878/up_down_CRE/cre_with_score"
chrom_list = ['chr1']

current_cell_line = "GM12878" # 默认值
print(f"当前分析细胞系: {current_cell_line}")

# 汇总所有染色体数据
all_data = []
for chrom in chrom_list:
    csv_path = os.path.join(input_dir, f"{chrom}_processed_with_scores.csv")
    if not os.path.exists(csv_path):
        print(f"[跳过] 未找到文件: {csv_path}")
        continue

    # 读取 CSV 文件并删除 attn_score 和 distance_to_g 列中的 NaN 值
    df = pd.read_csv(csv_path).dropna(subset=['attn_score', 'distance_to_g'])

    # 计算绝对距离和对数距离
    df['abs_distance'] = np.abs(df['distance_to_g'])
    # 添加1以避免 log10(0) 错误，这是处理距离为0的常见做法
    df['log_distance'] = np.log10(df['abs_distance'] + 1)
    all_data.append(df)

if not all_data:
    raise ValueError("没有有效数据可分析，请检查输入路径和文件是否存在且包含数据。")

# 合并所有染色体的数据帧
full_df = pd.concat(all_data)

# 再次检查合并后的数据帧是否为空，以防所有文件都为空
if full_df.empty:
    raise ValueError("所有文件读取后数据为空，请检查CSV内容。")


all_distances = full_df['log_distance'].to_numpy()
all_scores = full_df['attn_score'].to_numpy()

plt.figure(figsize=(10, 6))

# 转换距离为 log 距离以便可视化
log_distances = np.log1p(np.abs(all_distances))

plt.figure(figsize=(8, 6))
sns.kdeplot(
    x=log_distances,
    y=all_scores,
    fill=True,
    cmap="viridis",
    levels=100,
    thresh=0.01
)

plt.xlabel('Log(Distance to Gene)')
plt.ylabel('Attention Score')
plt.title('2D KDE of Attention Score vs. Log(Distance)')
plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
from scipy.stats import spearmanr, kruskal
import pandas as pd
import numpy as np
import math

matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
matplotlib.rcParams['axes.unicode_minus'] = False    # 负号正常显示

# # 构建 log 距离分箱
log_bins = [-1.0, math.log10(50), math.log10(250), math.log10(1000), math.log10(1501)]
bin_labels = ['<50kb', '50-250kb', '250kb-1Mb', '1Mb-1.5Mb']
'''
调控元件直接相互作用）
50-250kb（中等距离调控，需染色质环化）
250kb-1Mb（远距离调控，TAD间作用）
1-1.5Mb（超远距离，特殊染色质结构）
'''
log_distances = np.log1p(np.abs(all_distances))
distance_bins = pd.cut(log_distances, bins=log_bins, labels=bin_labels)

plot_df = pd.DataFrame({
    'log_distance_bin': distance_bins,
    'attn_score': all_scores
})
# 绘制不同距离范围的attention分布
plt.figure(figsize=(10, 6))
sns.boxplot(x='log_distance_bin', y='attn_score', hue='log_distance_bin', data=plot_df, palette='Set3', legend=False)
plt.title('不同距离分箱的attention分布')
plt.xlabel('距离(log binned)')
plt.ylabel('Attention score')
plt.tight_layout()
plt.show()
# Kruskal-wallis检验多个分箱是否存在显著差异
groups = [group['attn_score'].values for _, group in plot_df.groupby('log_distance_bin') if not group.empty]
if len(groups) >= 2:
    stat, p = kruskal(*groups)
    print(f"[Kruskal-Wallis] 不同距离bin attention差异：H={stat:.4f}, p={p:.4e}")
else:
    print("Kruskal-Wallis 检验失败：有效分组数不足")
# 计算Spearman相关系数
r, p = spearmanr(np.abs(all_distances), all_scores)   # 距离越远， attention越低，且这个趋势非常显著
print(f"[Spearman] attention与距离绝对值的相关性：r={r:.4f}, p={p:.4e}")
# 说明模型确实有生物学意义，越近的调控元件，对基因影响更大
