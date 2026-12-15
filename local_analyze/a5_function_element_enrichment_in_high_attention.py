# 验证增强子启动子是否富集在高分元件上
import os
import pandas as pd
import numpy as np
import pybedtools
from scipy.stats import fisher_exact

def read_annotation_bed(bed_path):
    # 读取 BED 文件，只保留前10列，避免一些注释文件过长
    cols = ['chrom', 'start', 'end', 'id', 'score', 'strand', 'thickStart', 'thickEnd', 'rgb', 'annotation']
    bed_df = pd.read_csv(bed_path, sep='\t', header=None, names=cols, usecols=range(10))
    return bed_df

def annotate_cre_with_bed(cre_path, bed_df, output_path=None):
    cre_df = pd.read_csv(cre_path)
    bed_df['start'] = bed_df['start'].astype(int)
    bed_df['end'] = bed_df['end'].astype(int)
    merge_cols = ['chrom', 'start', 'end', 'annotation']

    annotated = pd.merge(cre_df, bed_df[merge_cols], on=['chrom', 'start', 'end'], how='left')
    if output_path:
        annotated.to_csv(output_path, index=False)
        print(f"{os.path.basename(output_path)} 保存完成")
    return annotated

def read_cre_csv_to_bedtool(cre_df):
    df = cre_df
    df = df[['chrom', 'start', 'end']].copy()
    df['chrom'] = df['chrom'].astype(str)
    return pybedtools.BedTool.from_dataframe(df), df

def load_reference_bed(bed_path):
    return pybedtools.BedTool(bed_path)

def get_overlap_set(cre_bed, reference_bed, overlap_fraction=0.5):
    # 找出与 reference 至少重叠指定比例的 CRE
    overlap = cre_bed.intersect(reference_bed, wa=True, u=True, f=overlap_fraction)
    return set((iv.chrom, iv.start, iv.end) for iv in overlap)

def annotate_cre(cre_df, enhancer_bed, promoter_bed, output_path):
    cre_bedtool, cre_coords_df = read_cre_csv_to_bedtool(cre_df)
    enhancer_ref = load_reference_bed(enhancer_bed)
    promoter_ref = load_reference_bed(promoter_bed)

    enhancer_overlap = get_overlap_set(cre_bedtool, enhancer_ref, overlap_fraction=0.5)
    promoter_overlap = get_overlap_set(cre_bedtool, promoter_ref, overlap_fraction=0.2)

    def check_overlap(row, overlap_set):
        return (str(row['chrom']), int(row['start']), int(row['end'])) in overlap_set

    cre_df['is_enhancer'] = cre_df.apply(lambda row: check_overlap(row, enhancer_overlap), axis=1)
    cre_df['is_promoter'] = cre_df.apply(lambda row: check_overlap(row, promoter_overlap), axis=1)

    cre_df.to_csv(output_path, index=False)
    print(f"{os.path.basename(output_path)}保存完成")
    return output_path


if __name__ == "__main__":
    score_dir = "./inputs/output/GM12878/up_down_CRE/cre_with_score"
    bed_path = "./inputs/output/GM12878/GM12878_DNA.bed"

    enhancer_bed = "./inputs/output/GM12878/analyze/enhancer/GM12878_tpenhancer_hg38.bed"
    promoter_bed = "./inputs/output/GM12878/f5/GM12878_promoters.bed"

    # 读取注释 bed
    bed_df = read_annotation_bed(bed_path)
    print(bed_df['annotation'].unique())

    # 遍历所有染色体文件，合并所有数据
    chromosomes = [f"chr{i}" for i in range(1,23)]
    # chromosomes = ['chr1']
    for chrom in chromosomes:
        cre_path = os.path.join(score_dir, f"{chrom}_processed_with_scores.csv")
        output_path = f'./inputs/output/GM12878/analyze/anno_promoter_enhancer/{chrom}_anno_promoter_enhancer.csv'
        if not os.path.exists(cre_path):
            print(f"[!] {cre_path} 不存在，跳过")
            continue

        intermediate_df = annotate_cre_with_bed(cre_path, bed_df, output_path=None)
        final_df = annotate_cre(intermediate_df, enhancer_bed, promoter_bed, output_path)

        print(f"{chrom}处理完成")
