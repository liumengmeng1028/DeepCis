# 顺式调控元件比对到hic上
import numpy as np
import pandas as pd
import cooler
from multiprocessing import Pool
import time

# 加载.cool文件
cool_file = "./resources/output/Panc1/hic/corrected_raw_matrix_1.cool"
c = cooler.Cooler(cool_file)

print("cool shape:", c.shape)  # (308839, 308839)

# 加载DNA片段
DNA_file = "./resources/output/Panc1/Panc1_DNA.bed"
fragments = pd.read_csv(DNA_file, sep="\t", header=None, usecols=[0, 1, 2], names=['chrom', 'start', 'end'])
print(f"Total fragments loaded:{len(fragments)}")
print(fragments.head(5))

# 分辨率
resolution = c.binsize
print(f"HiC resolution:{resolution} bp")  # 10000

# 将DNA片段映射到hic-bins
def locate_fragment(row, chrom_bins):  # row:Name: 38312, dtype: object chrom chr16 start 31094386 end 31094538
    chrom = row["chrom"]
    start, end = row["start"], row["end"]
    chrom_bins = chrom_bins[chrom_bins["chrom"] == chrom]  # 仅关注与当前 DNA 片段所在染色体相同的 bin，减少计算量
    start_idx = chrom_bins.index[(chrom_bins["start"] <= start) & (chrom_bins["end"] > start)]
    end_idx = chrom_bins.index[(chrom_bins["start"] <end) & (chrom_bins["end"] >= end)]

    if len(start_idx) > 0 and len(end_idx) > 0:
        return start_idx[0], end_idx[-1]
    else:
        return None

# 所有染色体区间信息
chrom_bins = c.bins()[:]
# print(chrom_bins)  #  chrom     start       end  weight   0       chr1         0     10000     1.0

# 按染色体分组处理
# chromosomes = fragments["chrom"].unique()
# 定义要处理的染色体列表
chromosomes = ["chr1", "chr2", "chr3", "chr4", "chr5", "chr6", "chr7", "chr8", "chr9", "chr10", "chr11", "chr12", "chr13", "chr14", "chr15", "chr16", "chr17", "chr18", "chr19", "chr20", "chr21", "chr22", "chrX"]
for chrom in chromosomes:
    print(f"Processing chromosome: {chrom}")

    # 检查权重是否为NaN
    weights = c.bins()["weight"].fetch(chrom)
    if np.isnan(weights).any():
        print(f"Warning: Normalization weights for {chrom} contain NaN.")

    # 筛选当前染色体片段
    chrom_fragments = fragments[fragments["chrom"] == chrom].copy()
    chrom_bins_subset = chrom_bins[chrom_bins["chrom"] == chrom]
    print(f"Number of fragments for {chrom}: {len(chrom_fragments)}")

    chrom_fragments['start'] = chrom_fragments["start"].astype(int)
    chrom_fragments['end'] = chrom_fragments['end'].astype(int)
    chrom_fragments["index_range"] = chrom_fragments.apply(lambda row: locate_fragment(row, chrom_bins_subset), axis=1)  # 表示对 fragments DataFrame 的每一行（row）应用函数 locate_fragment

    # 删除未匹配的片段
    chrom_fragments = chrom_fragments.dropna(subset=["index_range"]).reset_index(drop=True)  # 删除行后，原有的行索引可能不连续。使用 reset_index(drop=True) 重置索引，并丢弃原来的索引，生成一个从 0 开始的连续索引。
    print(f"Valid fragments for {chrom}: {len(chrom_fragments)}")

    # 构建当前染色体新的互作矩阵
    n = len(chrom_fragments)
    print(f"Matrix size for {chrom}: {n}x{n}")
    # 初始化新的n*n矩阵
    new_matrix = np.zeros((n, n))

    # 多线程计算
    # 预加载当前染色体的矩阵
    chrom_matrix = c.matrix(balance=True).fetch(chrom)

    # 提取当前染色体的索引范围
    chrom_start_index = chrom_bins_subset.index[0]

    def calculate_interaction(pair):
        i, row_i, j, row_j = pair
        start_i, end_i = row_i["index_range"]
        start_j, end_j = row_j["index_range"]

        # 将全局索引转换为局部索引
        start_i_local = start_i - chrom_start_index
        end_i_local = end_i - chrom_start_index
        start_j_local = start_j - chrom_start_index
        end_j_local = end_j - chrom_start_index

        # 检查索引是否有效
        if start_i_local < 0 or end_i_local >= chrom_matrix.shape[0]:
            print(f"Invalid row indices for {chrom}: start_i_local={start_i_local}, end_i_local={end_i_local}")
            return i, j, 0
        if start_j_local < 0 or end_j_local >= chrom_matrix.shape[1]:
            print(f"Invalid column indices for {chrom}: start_j_local={start_j_local}, end_j_local={end_j_local}")
            return i, j, 0

        # 提取子矩阵
        sub_matrix = chrom_matrix[start_i_local:end_i_local + 1, start_j_local:end_j_local + 1]

        if sub_matrix.size == 0:
            print(f"Empty sub-matrix detected for pair: ({i}, {j})")
            print(f"Fragment 1: Chromosome {row_i['chrom']}, Start {row_i['start']}, End {row_i['end']}")
            print(f"Fragment 2: Chromosome {row_j['chrom']}, Start {row_j['start']}, End {row_j['end']}")
            print(f"Start_i:{start_i}, End_i:{end_i}, Start_j:{start_j}, End_j:{end_j}")

        mean_value = sub_matrix.mean()
        return i, j, mean_value

    # 设置线程数
    batch_size = 64
    THREADS = 8
    print(f"Using {THREADS} threads and batch size {batch_size} for {chrom}")

    for batch_start in range(0, n, batch_size):
        batch_end = min(batch_start + batch_size, n)

        start_time = time.time()
        print(f"Processing batch {batch_start}-{batch_end} for {chrom}...")

        # 为当前批次创建任务列表, 任务列表的构建阶段和任务的执行阶段是分开的
        tasks = [(i, chrom_fragments.iloc[i], j, chrom_fragments.iloc[j]) for i in range(batch_start,batch_end) for j in range(i, n)]  # 只计算上三角

        # 并行计算
        with Pool(processes=THREADS) as pool:
            results = pool.map(calculate_interaction, tasks)

        # 填充矩阵
        for i, j, mean_value in results:
            new_matrix[i, j] = mean_value
            new_matrix[j, i] = mean_value

        end_time = time.time()
        print(f"Batch {batch_start}-{batch_end} completed in {end_time - start_time:.2f} seconds")

    # 输出新的互作矩阵
    print(f"New interaction matrix:{new_matrix.shape}")
    print(new_matrix.shape)

    # 保存当前染色体的矩阵
    chrom_info = chrom_fragments[['chrom', 'start', 'end']].values
    output_file = f"./resources/output/Panc1/CRE_matrix/{chrom}_cCRE_matrix.npz"
    np.savez_compressed(output_file, new_matrix=new_matrix, chrom_info=chrom_info)

    print(f"Matrix and fragment info for {chrom} saved to {output_file}")
