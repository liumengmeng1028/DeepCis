import os
import pandas as pd
from collections import defaultdict  # defaultdict(int)（自动为新键设定默认值为 0）：
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 设置目录路径
input_dir = "./inputs/output/GM12878/up_down_CRE/cre_with_score"
chrom_list = ['chr1', 'chr2', 'chr3', 'chr4', 'chr5', 'chr6', 'chr7', 'chr8',
              'chr9', 'chr10', 'chr11', 'chr12', 'chr13', 'chr14', 'chr15', 'chr16',
              'chr17', 'chr18', 'chr19', 'chr20', 'chr21', 'chr22']

# 保存每个染色体的 annotation 统计结果
per_chrom_counts = {}
overall_counts = {}

for chrom in chrom_list:
    csv_path = os.path.join(input_dir, f'{chrom}_processed_with_scores.csv')

    if not os.path.exists(csv_path):
        print(f"[跳过] 未找到文件: {csv_path}")
        continue
    df = pd.read_csv(csv_path)

    # 统计当前染色体 annotation 分布
    ann_counts = df['annotation'].value_counts().to_dict()

    per_chrom_counts[chrom] = ann_counts

    for ann, count in ann_counts.items():
        if ann in overall_counts:
            overall_counts[ann] += count
        else:
            overall_counts[ann] = count

# 输出每个染色体统计
print("\n=== 每个染色体 annotation 统计 ===")
for chrom, counts in per_chrom_counts.items():
    print(f"\n{chrom}")
    for ann, count in counts.items():
        print(f"  {ann}: {count}")

# 输出总统计
print("\n=== 所有染色体 annotation 总计 ===")
for ann, count in overall_counts.items():
    print(f"{ann}: {count}")

# ================================
# 开始可视化
# ================================

# 设置图形样式
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# 创建图形
fig, axes = plt.subplots(2, 2, figsize=(20, 16))
fig.suptitle('CRE Annotation Statistics Visualization', fontsize=16, fontweight='bold')

# 1. 总体annotation分布饼图
ax1 = axes[0, 0]
labels = list(overall_counts.keys())
sizes = list(overall_counts.values())
colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))

wedges, texts, autotexts = ax1.pie(sizes, labels=labels, autopct='%1.1f%%',
                                  colors=colors, startangle=90)
ax1.set_title('Overall Annotation Distribution', fontsize=14, fontweight='bold')

# 调整文字大小
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')

# 2. 总体annotation分布条形图
ax2 = axes[0, 1]
sorted_items = sorted(overall_counts.items(), key=lambda x: x[1], reverse=True)
ann_names = [item[0] for item in sorted_items]
ann_counts = [item[1] for item in sorted_items]

bars = ax2.bar(ann_names, ann_counts, color=colors[:len(ann_names)])
ax2.set_title('Overall Annotation Counts', fontsize=14, fontweight='bold')
ax2.set_ylabel('Count')
ax2.tick_params(axis='x', rotation=45)

# 在条形图上添加数值标签
for bar, count in zip(bars, ann_counts):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
             f'{count}', ha='center', va='bottom', fontweight='bold')

# 3. 每个染色体的annotation分布热图
ax3 = axes[1, 0]

# 创建热图数据
all_annotations = set()
for counts in per_chrom_counts.values():
    all_annotations.update(counts.keys())
all_annotations = sorted(list(all_annotations))

# 构建数据矩阵
heatmap_data = []
chrom_labels = []
for chrom in chrom_list:
    if chrom in per_chrom_counts:
        chrom_labels.append(chrom)
        row = []
        for ann in all_annotations:
            count = per_chrom_counts[chrom].get(ann, 0)
            row.append(count)
        heatmap_data.append(row)

heatmap_df = pd.DataFrame(heatmap_data, index=chrom_labels, columns=all_annotations)

# 绘制热图
im = ax3.imshow(heatmap_df.values, cmap='YlOrRd', aspect='auto')
ax3.set_xticks(range(len(all_annotations)))
ax3.set_xticklabels(all_annotations, rotation=45, ha='right')
ax3.set_yticks(range(len(chrom_labels)))
ax3.set_yticklabels(chrom_labels)
ax3.set_title('Annotation Distribution per Chromosome (Heatmap)', fontsize=14, fontweight='bold')

# 添加颜色条
plt.colorbar(im, ax=ax3, label='Count')

# 4. 每个染色体的总annotation数量
ax4 = axes[1, 1]
chrom_totals = {}
for chrom, counts in per_chrom_counts.items():
    chrom_totals[chrom] = sum(counts.values())

chroms = list(chrom_totals.keys())
totals = list(chrom_totals.values())

bars = ax4.bar(chroms, totals, color=plt.cm.viridis(np.linspace(0, 1, len(chroms))))
ax4.set_title('Total Annotations per Chromosome', fontsize=14, fontweight='bold')
ax4.set_ylabel('Total Count')
ax4.tick_params(axis='x', rotation=45)

# 在条形图上添加数值标签
for bar, count in zip(bars, totals):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
             f'{count}', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.show()

# ================================
# 额外的详细可视化
# ================================

# 创建每个annotation类型在不同染色体上的分布图
fig2, ax = plt.subplots(figsize=(16, 10))

# 准备数据
chrom_data = []
for chrom in chrom_list:
    if chrom in per_chrom_counts:
        chrom_data.append(per_chrom_counts[chrom])
    else:
        chrom_data.append({})

# 创建堆叠条形图
bottom = np.zeros(len(chrom_data))
colors = plt.cm.Set3(np.linspace(0, 1, len(all_annotations)))

for i, ann in enumerate(all_annotations):
    counts = [data.get(ann, 0) for data in chrom_data]
    bars = ax.bar(range(len(chrom_data)), counts, bottom=bottom,
                  label=ann, color=colors[i], alpha=0.8)
    bottom += counts

ax.set_xlabel('Chromosome')
ax.set_ylabel('Count')
ax.set_title('Stacked Bar Chart: Annotation Distribution Across Chromosomes',
             fontsize=14, fontweight='bold')
ax.set_xticks(range(len(chrom_data)))
ax.set_xticklabels([chrom for chrom in chrom_list if chrom in per_chrom_counts],
                   rotation=45)
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()

# 创建统计摘要表
print("\n=== 统计摘要 ===")
print(f"总染色体数量: {len(per_chrom_counts)}")
print(f"总annotation类型数量: {len(all_annotations)}")
print(f"总annotation条目数量: {sum(overall_counts.values())}")

summary_df = pd.DataFrame({
    'Annotation': list(overall_counts.keys()),
    'Count': list(overall_counts.values()),
    'Percentage': [count/sum(overall_counts.values())*100 for count in overall_counts.values()]
})
summary_df = summary_df.sort_values('Count', ascending=False)
print("\n详细统计表:")
print(summary_df.to_string(index=False))

# 保存结果到CSV
summary_df.to_csv('annotation_summary.csv', index=False)
print("\n统计结果已保存到 'annotation_summary.csv'")

# 保存每个染色体的详细统计
detailed_df = pd.DataFrame(heatmap_data, index=chrom_labels, columns=all_annotations)
detailed_df.to_csv('per_chromosome_annotation_counts.csv')
print("每个染色体的详细统计已保存到 'per_chromosome_annotation_counts.csv'")
