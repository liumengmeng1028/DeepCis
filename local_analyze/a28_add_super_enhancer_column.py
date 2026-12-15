import os
import pandas as pd
from pybedtools import BedTool

def add_super_enhancer_column(processed_path, super_enhancer_bed_file, output_dir):
    """
    Adds super enhancer information to a cell line's processed results.
    """
    # Load the super enhancer BED file using pybedtools
    super_enhancers = BedTool(super_enhancer_bed_file)
    se_df = super_enhancers.to_dataframe()
    duplicate_rows = se_df.duplicated().sum()

    # Read the processed results CSV file
    df = pd.read_csv(processed_path)
    processed_bed = BedTool.from_dataframe(df[['chrom', 'start', 'end']])
    print(f"原始数据长度: {len(processed_bed)}")


    # Perform the intersection to find overlaps between processed data and super enhancers
    intersection = processed_bed.intersect(super_enhancers, wa=True, wb=True)

    # Convert intersection to DataFrame
    intersected_df = intersection.to_dataframe(names=['chrom', 'start', 'end', 'super_enhancer_chrom',
                                                      'super_enhancer_start', 'super_enhancer_end', 'SE_id', 'score'])
    print(f"交集数据长度: {len(intersected_df)}")

    if intersected_df.empty:
        print("No matches found for any super enhancers. Setting default values.")
        df['is_super_enhancer'] = False
        df['super_enhancer_position'] = ''
    else:
        intersected_df = intersected_df.drop_duplicates(
            subset=['chrom', 'start', 'end', 'super_enhancer_chrom', 'super_enhancer_start', 'super_enhancer_end'])
        print(f"去除重复后的交集数据长度: {len(intersected_df)}")
        grouped = intersected_df.groupby(['chrom', 'start', 'end']).apply(
            lambda x: ';'.join([f"{row['super_enhancer_chrom']}:{row['super_enhancer_start']}-{row['super_enhancer_end']}"
                                for _, row in x.iterrows()])
        ).reset_index(name='super_enhancer_position')

        df = pd.merge(df, grouped, on=['chrom', 'start', 'end'], how='left')
        df['is_super_enhancer'] = df['super_enhancer_position'].notna()

    # 保存更新后的 DataFrame 到指定的输出目录
    output_file = os.path.join(output_dir, os.path.basename(processed_path).replace('_results_with_groups.csv', '_add_super_enhancer.csv'))
    df.to_csv(output_file, index=False)
    print(f"Processed file saved: {output_file}")

def process_all_files(cell_line_dir, chromosomes, super_enhancer_bed_file, output_dir):
    for chrom in chromosomes:
        processed_path = os.path.join(cell_line_dir, f'{cell_line}_{chrom}_processed_results_with_groups.csv')
        print(f'Processing {cell_line}-{chrom}...')
        add_super_enhancer_column(processed_path, super_enhancer_bed_file, output_dir)

if __name__ == '__main__':
    output_base = './work/output/analyze/add_super_enhancer'

    cell_lines = ['GM12878', 'HepG2', 'HCT116', 'K562', 'HeLaS3']
    chromosomes = [f'chr{i}' for i in range(1, 23)]

    for cell_line in cell_lines:
        super_enhancer_bed_file = f'./work/data/database/dbSUPER/hg38/{cell_line}_hg38.bed'
        cell_line_dir = f'./work/output/analyze/in_same_tad_result/{cell_line}'
        output_dir = os.path.join(output_base, cell_line)
        if not os.path.exists(super_enhancer_bed_file):
            print(f"Warning: Super enhancer file not found: {super_enhancer_bed_file}")
            continue

        os.makedirs(output_dir, exist_ok=True)
        process_all_files(cell_line_dir, chromosomes, super_enhancer_bed_file, output_dir)
