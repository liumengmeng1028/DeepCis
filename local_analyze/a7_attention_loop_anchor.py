import os
import pandas as pd
from pybedtools import BedTool
from scipy.stats import ttest_ind
import matplotlib.pyplot as plt
import glob

def load_loop_anchors(loop_bedpe):
    loop_df = pd.read_csv(loop_bedpe, sep='\t', header=None, comment='#')
    anchors1 = loop_df[[0,1,2]]
    anchors1.columns = ['chrom', 'start', 'end']
    anchors2 = loop_df[[3,4,5]]
    anchors2.columns = ['chrom', 'start', 'end']
    return BedTool.from_dataframe(anchors1), BedTool.from_dataframe(anchors2)

def load_cre_with_score(cre_file):
    df = pd.read_csv(cre_file)
    # 确认必须含有这几列
    required_cols = ['chrom', 'start', 'end', 'attn_score']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"File {cre_file} missing required column: {col}")
    return df

def mark_anchor_cre(cre_df, anchor1_bed, anchor2_bed, overlap_frac=0.8):
    cre_bed = BedTool.from_dataframe(cre_df[['chrom', 'start', 'end']])
    overlap1 = cre_bed.intersect(anchor1_bed, f=overlap_frac, wa=True)
    overlap2 = cre_bed.intersect(anchor2_bed, f=overlap_frac, wa=True)

    overlap_idx1 = set([(x.chrom, x.start, x.end) for x in overlap1])
    overlap_idx2 = set([(x.chrom, x.start, x.end) for x in overlap2])

    cre_df['is_anchor'] = 0
    for i, row in cre_df.iterrows():
        key = (row['chrom'], row['start'], row['end'])
        if key in overlap_idx1 or key in overlap_idx2:
            cre_df.at[i, 'is_anchor'] = 1
    return cre_df

def main():
    loop_file = "./inputs/output/GM12878/analyze/loop/ENCFF041XLP.bedpe"
    cre_dir = "./inputs/output/GM12878/up_down_CRE/cre_with_score"
    output_dir = "./inputs/output/GM12878/analyze/cre_with_score_anchor_marked"
    save_dir = "./inputs/output/GM12878/plots/"
    os.makedirs(output_dir, exist_ok=True)

if __name__ == "__main__":
    main()
