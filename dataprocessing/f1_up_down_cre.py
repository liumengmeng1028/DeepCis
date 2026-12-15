# 找基因上下游的各200个调控元件

import pandas as pd
import numpy as np
import os

gene_df = pd.read_csv('./inputs/data/RNA/IMR90/IMR90_gene_tss_by_max_expr.csv', sep=',')

chromosomes = ["chr1", "chr2", "chr3", "chr4", "chr5", "chr6", "chr7", "chr8", "chr9", "chr10", "chr11", "chr12", "chr13","chr14", "chr15", "chr16", "chr17", "chr18", "chr19", "chr20", "chr21", "chr22", "chrX"]

for chrom in chromosomes:
    chr_gene_df = gene_df[gene_df["chrom"] == chrom]

    reg_elements_df = pd.read_csv(f"./inputs/data/encoded_DNA/IMR90/IMR90_{chrom}_DNA_sequence.csv", sep=',',
                               header=None, names=['chrom','start','end'], usecols=[0, 1, 2])
    reg_elements_df = reg_elements_df[["chrom", "start", "end"]]

    # print(reg_elements_df.head())

    # 找到转录本上下游最近的各90个调控元件
    def find_closest_elements(gene_row, reg_df, upstream=90, downstream=90, max_distance=1500000):
        # 筛选同一染色体的调控元件
        same_chrom = reg_df[reg_df['chrom']==gene_row['chrom']].copy()
        same_chrom['start'] = same_chrom['start'].astype(int)
        gene_row['tss'] = int(gene_row['tss'])
        same_chrom['distance'] = same_chrom['start']-gene_row['tss']

        # 只保留[distance] < max_distance的调控元件
        same_chrom = same_chrom[abs(same_chrom['distance']) < max_distance]

        # 上游元素，位置小于tss
        upstream_elements = same_chrom[same_chrom['distance'] < 0].nlargest(upstream, 'distance')
        # 下游元素，位置大于tss
        downstream_elements = same_chrom[same_chrom['distance']>=0].nsmallest(downstream, 'distance')

        # if len(upstream_elements) != upstream or len(downstream_elements) != downstream:
        #     return None, None  # 如果上下游元素不等于90个，返回 None
        # if len(upstream_elements) == upstream or len(downstream_elements) == downstream:
        #     return None, None  # 如果上下游元素等于90个，返回 None


        return upstream_elements, downstream_elements

    # 遍历每个基因，查找最近的上下游调控元件
    results = []


    for _, gene in chr_gene_df.iterrows():
        upstream, downstream = find_closest_elements(gene, reg_elements_df)

        if upstream is None or downstream is None:
            continue  # 跳过此基因

        # 添加基因id和方向标签
        upstream["gene_id"] = gene["gene_id"]
        upstream["direction"] = "upstream"
        upstream["tss"] = gene["tss"]

        downstream["gene_id"] = gene["gene_id"]
        downstream["direction"] = "downstream"
        downstream["tss"] = gene["tss"]

        # 合并上下游结果
        combined = pd.concat([upstream, downstream], axis=0)
        results.append(combined)

    # 只有当 results 非空时才保存数据
    if results:
        final_df = pd.concat(results, axis=0)
        save_dir = "./inputs/output/IMR90/up_down_CRE/all_0703"
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        final_df.to_csv(os.path.join(save_dir, f"{chrom}_up_down_cCRE.csv"), index=False)

        print(f"{chrom} has finished!")
    else:
        print(f"{chrom} has no valid gene.")

print("所有染色体处理完成")
