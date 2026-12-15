import os
import pyBigWig
import pandas as pd
from multiprocessing import Pool
import glob

base_dir = "./inputs/data/bigwig"
cell_lines = ['GM12878', 'K562', 'HepG2', 'HCT116', 'HeLaS3', "IMR90", "H1"]

marks = ['ATAC', 'CTCF', 'EP300', 'H2AFZ', 'H3K27ac', 'H3K27me3', 'H3K36me3',
         'H3K4me1', 'H3K4me2', 'H3K4me3', 'H3K79me2', 'H3K9ac', 'H3K9me3', 'H4K20me1',
         'POLR2A', 'POLR2AphosphoS5']

def read_bed_file(bed_path):
    regions = []
    if not os.path.exists(bed_path):
        print(f"警告: BED文件 {bed_path} 不存在")
        return regions
    with open(bed_path) as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                chrom, start, end = parts[:3]
                regions.append((chrom, int(start), int(end)))
    return regions

def extract_signal(bw_path, chrom, start, end):
    """从bigwig文件中提取信号值"""
    try:
        with pyBigWig.open(bw_path) as bw:
            values = bw.values(chrom, start, end)
            valid_values = [v for v in values if v is not None]
            return sum(valid_values)/len(valid_values) if valid_values else 0
    except Exception as e:
        print(f"处理 {bw_path} 时出错: {str(e)}")
        return 0

def process_cell_line(cell_line):
    print(f'\n开始处理细胞系：{cell_line}')

    bed_path = f"./inputs/output/{cell_line}/{cell_line}_DNA.bed"
    regions = read_bed_file(bed_path)
    if not regions:
        print(f"细胞系 {cell_line} 无有效区域，跳过")
        return None  # 处理失败时返回 None

    data = []
    for chrom, start, end in regions:
        region_data = {'chrom': chrom, 'start': start, 'end': end}
        # 为每个标记提取信号
        for mark in marks:
            bw_paths = glob.glob(os.path.join(base_dir, f"{cell_line}/{mark}/*.bigWig"))
            if not bw_paths:
                # print(f"警告: 在文件夹 {base_dir}/{cell_line}/{mark}/ 中未找到 bigwig 文件")
                region_data[mark] = 0
                continue
            bw_path = bw_paths[0] # 使用第一个匹配的文件
            signal = extract_signal(bw_path, chrom, start, end)
            region_data[mark] = signal
        data.append(region_data)

    df = pd.DataFrame(data)
    output_dir = './work/output/analyze/epi_result/{cell_line}/'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{cell_line}_epigenetic_signals.csv")
    df.to_csv(output_file, index=False)
    print(f"已保存 {output_file} (包含 {len(df)} 个区域)")
    return df

if __name__ == '__main__':
    """主函数，用于并行处理多个细胞系"""
    print(f"开始处理 {len(cell_lines)} 个细胞系...")
    # 使用多进程并行处理
    with Pool(processes=min(3, len(cell_lines))) as pool:
        results = pool.map(process_cell_line, cell_lines)
    # 过滤掉返回 None 的无效结果
    results = [result for result in results if result is not None]

    print("\n所有细胞系处理完成！")
