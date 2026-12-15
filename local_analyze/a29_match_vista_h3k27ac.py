import os
import pybedtools
from pybedtools import BedTool
import pandas as pd

base_dir = './work/data/database'
h3k27ac_dir = os.path.join(base_dir, 'H3K27ac')
vista_file = os.path.join(base_dir, "VISTA/VISTA_enhancer_output.txt")
output_dir = './work/data/database/vista_h3k27ac'
os.makedirs(output_dir, exist_ok=True)

cell_lines = ['GM12878', 'K562', 'HeLaS3', 'HCT116', 'HepG2']

# 读取VISTA增强子数据，跳过标题行
with open(vista_file, 'r') as f:
    lines = f.readlines()[1:]
tmp_vista_file = os.path.join(output_dir, 'temp_vista_enhancer.bed')
with open(tmp_vista_file, 'w') as temp_file:
    temp_file.writelines(lines)

# 加载VISTA增强子数据
vista_enhancer = pybedtools.BedTool(tmp_vista_file)

for cell_line in cell_lines:
    print(f"正在处理细胞系: {cell_line}")
    bed_file = os.path.join(h3k27ac_dir, f"{cell_line}_H3K27ac.bed")

    if not os.path.exists(bed_file):
        print(f"警告：{cell_line}的BED文件不存在{bed_file},跳过")
        continue

    output_file = os.path.join(output_dir, f"{cell_line}_vista_enhancer.bed")

    try:
        h3k27ac = pybedtools.BedTool(bed_file)
        result = vista_enhancer.intersect(h3k27ac, wa=True)
        # 直接保存交集结果为BED格式文件
        result.saveas(output_file)
        print(f"成功处理{cell_line}，结果已保存\n")
    except Exception as e:
        print(f"处理{cell_line}时出错：{str(e)}")

print("指定细胞系处理完成")
