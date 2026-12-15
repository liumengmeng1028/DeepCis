# 从f5数据库中获取启动子和增强子
import pandas as pd
import gzip
import urllib.parse
import re

# pd.set_option('display.max_columns', None)
# pd.set_option('display.max_rows', None)      # 显示所有行
# pd.set_option('display.width', None)  # 自动换行宽度为无限

# === 路径配置 ===
TPM_MATRIX_PATH = './tracks/output/f5/F5.hg38.enhancers.expression.tpm.matrix/F5.hg38.enhancers.expression.tpm.matrix'  # 增强子的表达矩阵
ENHANCER_BED_PATH = './tracks/output/f5/F5.hg38.enhancers.bed/F5.hg38.enhancers.bed'
CAGE_PEAKS_BED_PATH = './tracks/output/f5/hg38_fair+new_CAGE_peaks_phase1and2.bed/hg38_fair+new_CAGE_peaks_phase1and2.bed'
CAGE_ANNO_PATH = './tracks/output/f5/CAGE_annotation/hg38_liftover+new_CAGE_peaks_phase1and2_trans.txt'  # 未用到
CAGE_TPM_PATH = './tracks/output/f5/hg38_fairnew_CAGE_peaks_phase1and2_tpm.osc.txt/hg38_fairnew_CAGE_peaks_phase1and2_tpm.osc.txt'
SAMPLE_MAP_PATH = './tracks/output/f5/Human.sample_name2library_id.txt'

# === 目标细胞系 ===
TARGET_CELLS = ['GM12878', 'HepG2', 'K562']

# === 读取样本映射 ===
print("Loading sample ID mapping...")
sample_map = pd.read_csv(SAMPLE_MAP_PATH, sep='\t', header=None, names=['description', 'library_id'])
print(len(sample_map))
sample_map['cell'] = sample_map['description'].str.extract(r'(GM12878|HepG2|K562)') # 正则提取细胞系名

target_sample_ids = sample_map['library_id'].tolist()
print(len(target_sample_ids))

# === 提取活跃 enhancer ===
print("Loading enhancer TPM matrix...")
expr = pd.read_csv(TPM_MATRIX_PATH, sep='\t', index_col=0)

print("Reading enhancer BED file...")
bed = pd.read_csv(ENHANCER_BED_PATH, sep='\t', header=None, names=['chr', 'start', 'end', 'id'], usecols=[0, 1, 2, 3])

for cell in TARGET_CELLS:
    print(f"\nProcessing enhancer for {cell}...")
    sample_ids = sample_map[sample_map['cell'] == cell]['library_id'].tolist()
    print(sample_ids)
    if cell == 'K562':
        target_cols = ['CNhs12334', 'CNhs12335', 'CNhs12336']
    else:
        target_cols = [col for col in expr.columns if col in sample_ids]
    expr_target = expr[target_cols]
    print(expr_target)

    active_enhancers = expr_target[expr_target.max(axis=1) > 1] # 筛选增强子
    active_ids = set(active_enhancers.index)
    # print(f"active_ids: {list(active_ids)}")

    print(f"{cell}: Found {len(active_ids)} active enhancers.")

    bed_filtered = bed[bed['id'].isin(active_ids)]
    print(bed_filtered.shape)
    output_path = f"./tracks/output/f5/enhancer_result/{cell}_active_enhancers.bed"
    bed_filtered[['chr', 'start', 'end', 'id']].to_csv(output_path, sep='\t', header=False, index=False)
    print(f"Saved: {output_path}")

# === 提取活跃promoter ===
# 提取列名中的 library_id
def extract_library_id(col):
    match = re.search(r'\.(CNhs\d+)\.', col)
    return match.group(1) if match else None

# 解码
def extract_cell_line(col_name):
    decoded = urllib.parse.unquote(col_name)
    match = re.search(r'cell line: (\w+).*?(biol_rep\d)', decoded)
    return match.group(1) if match else "unknown"

print("Loading CAGE peak TPM matrix...")
cage_expr = pd.read_csv(CAGE_TPM_PATH, sep='\t', comment='#', index_col=0)
print(cage_expr)
# 构建列名到 library_id 的映射
expr_cols = cage_expr.columns
col_library_ids = [extract_library_id(c) for c in expr_cols]
print(col_library_ids)

# 列名映射到library_id
col_map_df = pd.DataFrame({
    'column_name': expr_cols,
    'library_id': col_library_ids
})
print(col_map_df.head())
# 合并 sample_map 获取细胞系信息
merged = pd.merge(col_map_df, sample_map, on='library_id', how='left')
print(merged)

print("Reading CAGE BED file...")
bed_cage = pd.read_csv(CAGE_PEAKS_BED_PATH, sep='\t', header=None,
                       names=['chr', 'start', 'end', 'name', 'score', 'strand'], usecols=[0, 1, 2, 3, 4, 5])
print(bed_cage.head())

for cell in TARGET_CELLS:
    print(f"\nProcessing promoters for {cell}...")
    if cell == 'K562':
        cell_cols = merged[merged['cell'] == cell]['column_name'].tolist()
        target_cols = ['CNhs12334', 'CNhs12335', 'CNhs12336']
        cell_cols = [col for col in cell_cols if any(t in col for t in target_cols)]
    else:
        cell_cols = merged[merged['cell'] == cell]['column_name'].tolist()
    print(len(cell_cols))
    cage_expr_target = cage_expr[cell_cols]

    available_cage_peaks = cage_expr_target[cage_expr_target.max(axis=1) > 1]
    print(available_cage_peaks)
    active_peaks_ids = set(available_cage_peaks.index)
    # print(list(active_peaks_ids))
    print(f"{cell}: Found {len(active_peaks_ids)} active CAGE peaks.")

    bed_active = bed_cage[bed_cage['name'].isin(active_peaks_ids)]
    output_path = f'./tracks/output/f5/promoter_result/{cell}_promoters.bed'
    bed_active.to_csv(output_path, sep='\t', header=False, index=False)
    print(f"Saved:{output_path}")
