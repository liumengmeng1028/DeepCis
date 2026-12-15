import os
# 设置 pybedtools 的临时目录
import tempfile
import pybedtools
import pandas as pd
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import gc

# 设置 PyBedTools 临时目录
def setup_temp_dir():
    tmp_dir = os.path.abspath("./work/temp/")
    os.makedirs(tmp_dir, exist_ok=True)
    os.environ['TMPDIR'] = tmp_dir
    pybedtools.helpers.set_tempdir(tmp_dir)

# ================================
# 读TAD，转BedTool
# ================================
def tad_to_bed(tad_file):
    # 确保文件存在
    if not os.path.exists(tad_file):
        raise FileNotFoundError(f"TAD file not found: {tad_file}")
    tad_cols = ['chrom', 'start', 'end', 'tad_id', 'score', 'dot', 'start2', 'end2', 'color']
    tad_df = pd.read_csv(tad_file, sep='\t', header=None, names=tad_cols)
    tad_df['chrom'] = tad_df['chrom'].apply(lambda x: x if x.startswith('chr') else 'chr'+ x)
    # print("TAD BED(测试):", tad_bed)
    return pybedtools.BedTool.from_dataframe(tad_df[['chrom', 'start', 'end', 'tad_id']])

def df_to_bed(sub_df):
    sub_df = sub_df.copy()
    return pybedtools.BedTool.from_dataframe(sub_df[['chrom', 'start', 'end']])

# 处理每个基因
def process_gene(args):

    gene_id, group, tad_bed = args  # 解包 args，将其中的 基因 ID（gene_id）和基因的相关数据（group）分别赋给变量。
    chrom = group['chrom'].iloc[0]
    g_pos = group['G_pos'].iloc[0]

    # 创建基因的bed文件
    tss_upstream = 1000
    tss_downstream = 1000

    # 定义上下游各1000个碱基对的基因区域
    gene_bed = pybedtools.BedTool(f"{chrom}\t{g_pos-tss_upstream}\t{g_pos+tss_downstream}\t{gene_id}\n", from_string=True)
    # print("gene_bed:\n", gene_bed)
    # print('tad_bed:\n', tad_bed)
    overlap_tads = gene_bed.intersect(tad_bed, wa=True, wb=True)   # 计算基因与TAD的交集
    # print("OVERLAP_TADS（测试）:", overlap_tads)

    # 创建完全独立的副本来避免SettingWithCopyWarning
    group = group.copy(deep=True)
    group.reset_index(drop=True, inplace=True)

    # 存储每个比例的结果
    overlap_ratios = [0.5, 0.8]
    for ratio in overlap_ratios:
        group[f'in_same_tad_{ratio}'] = [False] * len(group)
        group[f'tad_start_{ratio}'] = [None] * len(group)  # 存储与基因重叠的 TAD 区域的起始和结束位置。
        group[f'tad_end_{ratio}'] = [None] * len(group)

    # 如果该基因没有与任何TAD重叠，返回原始数据
    if len(overlap_tads) == 0:
        return group

    # 处理与基因重叠的TAD
    tads_for_gene = [pybedtools.Interval(interval[4], int(interval[5]), int(interval[6])) for interval in overlap_tads]
    # print("TAD_FOR_GENE（测试）:", tads_for_gene)
    gene_tad_merged = pybedtools.BedTool(tads_for_gene).sort().merge()  # 基因可能会与多个 TAD 区域 有交集，最后让每个基因只对应一个TAD

    # 将该基因对应的调控元件转化为bedtool
    elements_bed = df_to_bed(group)
    intersect_result = elements_bed.intersect(gene_tad_merged, wao=True)

    # 对每个元素，检查它是否位于TAD内
    for idx, (elem, intersect) in enumerate(zip(elements_bed, intersect_result)):
        elem_len = int(elem.end) - int(elem.start)
        if elem_len == 0:
            continue

        fields = intersect.fields
        try:
            max_overlap = int(fields[-1])  # 最后一列为 overlap 长度
            overlap_ratio = max_overlap / elem_len if elem_len > 0 else 0
            tad_start = int(fields[4]) if overlap_ratio > 0 else None
            tad_end = int(fields[5]) if overlap_ratio > 0 else None
        except (ValueError, IndexError):
            max_overlap = 0
            overlap_ratio = 0
            tad_start = None
            tad_end = None

        group.loc[idx, 'max_overlap'] = max_overlap

        for ratio in overlap_ratios:
            if overlap_ratio >= ratio:
                group.loc[idx, f'in_same_tad_{ratio}'] = True
                group.loc[idx, f'tad_start_{ratio}'] = tad_start
                group.loc[idx, f'tad_end_{ratio}'] = tad_end
    return group

def process_cell_line(cell_line, tad_bed, score_dir, chrom_list):
    output_dir = f'./work/output/analyze/in_same_tad_result/{cell_line}'
    os.makedirs(output_dir, exist_ok=True)

    for chrom in chrom_list:
        file = os.path.join(score_dir, cell_line, f"{chrom}_processed_with_scores.csv")
        if os.path.exists(file):
            print(f"Processing {cell_line} - {chrom}...")
            df = pd.read_csv(file)

            # 为当前染色体准备数据
            chrom_results = [(gene_id, group, tad_bed) for gene_id, group in df.groupby('gene_id')]

            if not chrom_results:
                print(f"[Warning] No data found for {cell_line} - {chrom}")
                continue

            # 进行并行处理
            with Pool(processes=8) as pool:
                results = list(tqdm(pool.imap(process_gene, chrom_results, chunksize=4),
                                    total=len(chrom_results),
                                    desc=f"{cell_line}-{chrom}"))
            # 合并当前染色体的结果
            if results:
                result_df = pd.concat(results, ignore_index=True)
                # 分别保存每个染色体的结果
                output_file = os.path.join(output_dir, f"{cell_line}_{chrom}_processed_results.csv")
                result_df.to_csv(output_file, index=False)
                print(f"[✓] {cell_line} {chrom} results saved to {output_file}")
            else:
                print(f"[Warning] No results generated for {cell_line} - {chrom}")
            # 清理内存
            del df, chrom_results, results
            gc.collect()  # 强制进行垃圾回收
        else:
            print(f"[Skip] {file} not found.")

    print(f"[✓] All chromosomes for {cell_line} processed!")



if __name__ == "__main__":
    setup_temp_dir()
    tad_dir = "./work/output/analyze/tad_result/"
    score_dir = "./work/output/cre_with_score/"
    # cell_lines = ["GM12878", "HepG2", "K562", "HCT116", "HeLaS3", "IMR90", "H1"]
    cell_lines = ["GM12878"]
    chrom_list = ["chr1", "chr2", "chr3", "chr4", "chr5", "chr6", "chr7", "chr8", "chr9", "chr10", "chr11", "chr12",
                  "chr13", "chr14", "chr15", "chr16", "chr17", "chr18", "chr19", "chr20", "chr21", "chr22"]

    for cell_line in cell_lines:
        print(f"开始处理{cell_line}...")
        tad_file = os.path.join(tad_dir, cell_line, f"{cell_line}_40kb_TAD_min4_max10_step1_domains.bed")
        tad_bed =tad_to_bed(tad_file)
        process_cell_line(cell_line, tad_bed, score_dir, chrom_list)
    print("\n所有细胞系处理完成！")
