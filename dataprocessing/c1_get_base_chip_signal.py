# 这一步根据调控元件序列，得到每个碱基对应的bigwig中的信号值(逐个碱基)
import os
import pandas as pd
import pyBigWig
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

# 输入输出目录
input_dir = "./resources/data/GM12878/"
output_dir = "./resources/output/GM12878/"
BED_FILE = "./resources/output/GM12878/GM12878_DNA.bed"

# 读取BED文件
bed_df = pd.read_csv(BED_FILE, sep='\t', header=None, names=['chrom', 'start', 'end'], usecols=[0, 1, 2])

def process_bigwig_files_by_chrom(chrom, bed_df, folder):
    results = []
    folder_path = os.path.join(input_dir, folder)

    # 获取所有bigWig文件
    bigwig_files = [f for f in os.listdir(folder_path) if f.endswith(".bigWig")]
    print(f"Processing chromosome {chrom} with files {bigwig_files}")

    # 仅保留指定染色体的区域
    chrom_bed_df = bed_df[bed_df["chrom"] == chrom]

    # 打开所有bigWig文件
    bigwig_handles = {bw_file: pyBigWig.open(os.path.join(folder_path, bw_file)) for bw_file in bigwig_files}

    # 遍历每个区域
    for _, row in chrom_bed_df.iterrows():
        chrom = row["chrom"]
        start = row["start"]
        end = row["end"]

        # 初始化信号值数组
        position_signals = np.zeros((end - start, len(bigwig_files)))

        # 遍历每个bigWig文件
        for i, bigwig_file in enumerate(bigwig_files):
            bw = bigwig_handles[bigwig_file]
            # 批量获取信号值
            signal_values = bw.values(chrom, start, end)
            signal_values = np.nan_to_num(signal_values, nan=0.0)  # 将NaN替换为0.0
            position_signals[:, i] = signal_values

        # 遍历每个位置
        for pos in range(start, end):
            # 获取当前碱基的信号值
            signals = position_signals[pos - start, :]  # pos-start表示相对索引
            mean_signal = np.mean(signals)

            # 将结果添加到列表中
            result = {
                "chrom": chrom,
                "start": start,
                "end": end,
                "position": pos,
                **{f"signal_{bigwig_file}": signals[i] for i, bigwig_file in enumerate(bigwig_files)},
                "mean_signal": mean_signal,
            }
            results.append(result)

    # 关闭所有bigWig文件
    for bw in bigwig_handles.values():
        bw.close()

    # 将结果转换为DataFrame
    result_df = pd.DataFrame(results)

    # 保存结果
    output_file = os.path.join(output_dir, f"{folder}_{chrom}_signal_values.csv")
    result_df.to_csv(output_file, index=False)
    print(f"Saved results for {folder} - {chrom} to {output_file}")

def main():
    # 获取所有文件夹
    specified_folders = ["H3K4me3", "EP300"]

    # 检查文件是否存在
    valid_folders = []
    for folder in specified_folders:
        folder_path = os.path.join(input_dir, folder)
        if os.path.isdir(folder_path):
            valid_folders.append(folder)
        else:
            print(f"Warning: Folder '{folder}' does not exist in {input_dir}. Skipping.")
    if not valid_folders:
        print("No valid folders to process. Exiting.")
        return

    print("Processing folders:", valid_folders)

    # 按染色体分组处理
    unique_chromosomes = bed_df["chrom"].unique()

    # 使用多线程进行处理
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = []
        for folder in valid_folders:
            for chrom in unique_chromosomes:
                futures.append(executor.submit(process_bigwig_files_by_chrom, chrom, bed_df, folder))

        # 等待所有任务完成
        for future in as_completed(futures):
            future.result()

if __name__ == "__main__":
    main()
