import argparse
import os
import h5py


def merge_h5_files(output_path, h5_file_paths):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with h5py.File(output_path, 'w') as f_out:
        for h5_path in h5_file_paths:
            if not os.path.exists(h5_path):
                raise FileNotFoundError(f"Missing required HDF5 file: {h5_path}")

            parts = os.path.normpath(h5_path).split(os.sep)
            cell_type = parts[-4]

            with h5py.File(h5_path, 'r') as f_in:
                for gene_key in f_in.keys():
                    new_key = f"{cell_type}_{gene_key}"
                    f_in.copy(gene_key, f_out, name=new_key)

            print(f"Merged: {h5_path}")

    print(f"All files merged into: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge per-chromosome HDF5 files by manuscript split.")
    parser.add_argument("--dim", type=int, choices=[32, 64], default=32, help="Hi-C SVD dimension (32 or 64).")
    parser.add_argument("--input-root", default="./work/output", help="Root directory containing per-cell sample folders.")
    parser.add_argument("--output-root", default="./work/sample_new", help="Output root directory for merged HDF5 files.")
    args = parser.parse_args()

    target_dirs = ['GM12878', 'HepG2', 'K562', 'HeLaS3']
    train_chroms = [f'chr{i}_log_norm.h5' for i in range(1, 23) if i not in (6, 16)]
    train_paths, valid_paths, test_paths = [], [], []

    for dir_name in target_dirs:
        dir_path = os.path.join(args.input_root, dir_name, 'sample', f'sample_overall_{args.dim}_16_0703')
        if not os.path.exists(dir_path):
            raise FileNotFoundError(f"Missing cell sample directory: {dir_path}")
        train_paths.extend(os.path.join(dir_path, f) for f in train_chroms)
        valid_paths.append(os.path.join(dir_path, 'chr16_log_norm.h5'))
        test_paths.append(os.path.join(dir_path, 'chr6_log_norm.h5'))

    out_dir = os.path.join(args.output_root, f'sample_overall_{args.dim}_16_0707')
    merge_h5_files(os.path.join(out_dir, "merged_train_log_norm.h5"), train_paths)
    merge_h5_files(os.path.join(out_dir, "merged_valid_log_norm.h5"), valid_paths)
    merge_h5_files(os.path.join(out_dir, "merged_test_log_norm.h5"), test_paths)