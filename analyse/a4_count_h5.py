import os
import h5py

dir_path = ('./work/output/IMR90/sample/sample_overall_32_16_0703')

total = 0

for file_name in sorted(os.listdir(dir_path)):
    if file_name.endswith('.h5'):
        file_path = os.path.join(dir_path, file_name)
        try:
            with h5py.File(file_path, 'r') as f:
                num_keys = len(f.keys())
                print(f"{file_name}: {num_keys} samples")
                total += num_keys
        except Exception as e:
            print(f"Error reading {file_name}: {e}")

print(f"\nTotal samples across all files: {total}")
