import os
import h5py

def merge_h5_files(output_path, h5_file_paths):
    with h5py.File(output_path, 'w') as f_out:
        for h5_path in h5_file_paths:
            if not os.path.exists(h5_path):
                print(f"File not found: {h5_path}")
                continue

            # 细胞系名 + 染色体名（例如 GM12878_chr1）
            parts = h5_path.split('/')
            cell_type = parts[-4]

            with h5py.File(h5_path, 'r') as f_in:
                for gene_key in f_in.keys():
                    new_key = f"{cell_type}_{gene_key}"
                    f_in.copy(gene_key, f_out, name=new_key)

            print(f"Merged: {h5_path}")

    print(f"All files merged into: {output_path}")

root_dir = './work/output/'
target_dirs = ['K562']
train_paths = []
valid_paths = []
test_paths = []

for dir_name in target_dirs:
    dir_path = os.path.join(root_dir, dir_name, 'sample', 'sample_overall_32_16_0703')
    if os.path.exists(dir_path):
        train_paths.extend([os.path.join(dir_path, f) for f in
                            ['chr1_log_norm.h5', 'chr2_log_norm.h5', 'chr3_log_norm.h5', 'chr4_log_norm.h5',
                             'chr5_log_norm.h5', 'chr6_log_norm.h5', 'chr7_log_norm.h5', 'chr8_log_norm.h5',
                             'chr9_log_norm.h5', 'chr10_log_norm.h5', 'chr11_log_norm.h5', 'chr12_log_norm.h5',
                             'chr13_log_norm.h5', 'chr14_log_norm.h5', 'chr15_log_norm.h5', 'chr16_log_norm.h5', 'chr17_log_norm.h5', 'chr18_log_norm.h5',
                             'chr19_log_norm.h5', 'chr20_log_norm.h5', 'chr21_log_norm.h5', 'chr22_log_norm.h5']])

        # valid_paths.extend([os.path.join(dir_path, f) for f in
        #                     ['chr8_log_norm.h5', 'chr9_log_norm.h5', 'chr18_log_norm.h5']])
        # test_paths.extend([os.path.join(dir_path, f) for f in
        #                     ['chr6_log_norm.h5']])

# 合并训练集 HDF5 文件
merge_h5_files("./work/output/K562/sample/sample_overall_32_16_0703/merged_K562_log_norm.h5", train_paths)
# merge_h5_files("./work/sample_new/sample_overall_64_16_new/merged_valid_log_norm.h5", valid_paths)
# merge_h5_files("./work/sample_new/sample_overall_64_16_new/merged_test_log_norm.h5", test_paths)
