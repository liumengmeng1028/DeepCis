import pandas as pd
import os

def process_file(file_path):
    df = pd.read_csv(file_path)

    def get_distance_group(distance):
        abs_distance = abs(distance)
        if abs_distance <= 50000:
            return '0-50kb'
        elif abs_distance <= 250000:
            return '50-250kb'
        elif abs_distance <= 1000000:
            return '250-1000kb'
        elif abs_distance <= 1500000:
            return '1000-1500kb'
        else:
            return 'greater than 1500kb'
    df['distance_group'] = df['distance'].apply(get_distance_group)
    output_file = file_path.replace('.csv', '_with_groups.csv')
    df.to_csv(output_file, index=False)

    print(f"处理文件{file_path}并保存为{output_file}")

if __name__ == '__main__':
    cell_lines = ['GM12878']
    chromosomes = ['chr1', 'chr2', 'chr3', 'chr4', 'chr5', 'chr6', 'chr7', 'chr8', 'chr9',
                   'chr10', 'chr11', 'chr12', 'chr13', 'chr14', 'chr15', 'chr16', 'chr17', 'chr18',
                   'chr19', 'chr20', 'chr21', 'chr22',]
    for cell_line in cell_lines:
        for chrom in chromosomes:
            print(f"Processing {cell_line}-{chrom}")
            file_path = f"./work/output/analyze/in_same_tad_result/{cell_line}/{cell_line}_{chrom}_processed_results.csv"
            if os.path.exists(file_path):
                process_file(file_path)
            else:
                print(f"文件不存在: {file_path}")
    print("所有文件处理完成。")
