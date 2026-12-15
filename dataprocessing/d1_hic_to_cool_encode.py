# hic转化为cool形式
import numpy as np
import os
import hicstraw
import pandas as pd

def process_hic_file(hic_file, resolution, output_base_dir):

    cell_line = hic_file.split("/")[-3]
    output_dir = os.path.join(output_base_dir, cell_line)
    # 设置文件名，按分辨率添加后缀
    cool_file = os.path.join(output_dir, f"{cell_line}_40kb.cool")

    data_type = 'observed'  # 选择数据类型：'observed' 或 'oe' (observed/expected)
    normalization = "NONE"  # 归一化方式，例如 NONE, VC, VC_SQRT, KR, SCALE 等

    # 加载 .hic 文件
    hic = hicstraw.HiCFile(hic_file)

    # 检查分辨率是否可用
    resolutions = hic.getResolutions()
    print("Available resolutions in the .hic file:")
    for res in resolutions:
        print(f"{res}bp")

    assert resolution in resolutions, \
        f"{resolution} is not part of the possible resolutions {', '.join(map(str, resolutions))}"

    # 获取染色体大小信息
    chrom_sizes = pd.Series({chrom.name: chrom.length for chrom in hic.getChromosomes() if chrom.name != "All"})
    genome_id = hic.getGenomeID()

    # 首先写入染色体大小信息
    with open(f"{genome_id}_{resolution}.size", 'w') as fsize:  # 添加分辨率到文件名
        for chrom in hic.getChromosomes():
            if chrom.name != "All":
                fsize.write(f"{chrom.name}\t{chrom.length}\n")

    # 写入接触频率数据到文本文件
    txt_file = cool_file.replace('.cool', ".txt")  # 文件名中加入分辨率
    with open(txt_file, 'w') as fo:
        for i in range(len(chrom_sizes)):
            for j in range(i, len(chrom_sizes)):
                chrom1 = chrom_sizes.index[i]
                chrom2 = chrom_sizes.index[j]
                result = hicstraw.straw(data_type, normalization, hic_file, chrom1, chrom2, 'BP', resolution)
                for k in range(len(result)):
                    start1 = result[k].binX
                    start2 = result[k].binY
                    end1 = start1 + resolution  # 计算终止位置
                    end2 = start2 + resolution  # 计算终止位置
                    value = result[k].counts
                    fo.write(f"{chrom1}\t{start1}\t{end1}\t{chrom2}\t{start2}\t{end2}\t{value}\n")

    # 使用 cooler 将数据加载到 .cool 文件中
    os.system(f"cooler load -f bg2 {genome_id}_{resolution}.size:{resolution} {txt_file} {cool_file}")

# 设置多个 .hic 文件的路径
hic_files = [
    './resources/data/GM12878/hic/GM12878.hic',
    './resources/data/HepG2/hic/HepG2.hic',
    './resources/data/IMR90/hic/IMR90.hic',
    './resources/data/K562/hic/K562.hic',
    './resources/data/Panc1/hic/Panc1.hic'
]

resolution = 40000  # 设置分辨率

# 设置输出目录
output_base_dir = './resources/output/'

for hic_file in hic_files:
    process_hic_file(hic_file, resolution, output_base_dir)
