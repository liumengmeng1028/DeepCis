import os
import pandas as pd
import glob

input_dir = "./resources/output/Panc1/encoded_DNA/"
output_dir = "./resources/output/Panc1/encoded_DNA_base/"

os.makedirs(output_dir, exist_ok=True)

files = os.path.join(input_dir, "Panc1_chr*_DNA_sequence.csv")
file_list = glob.glob(files)

def process_file(file_path):
    data = pd.read_csv(file_path, header=None)

    expanded_data = []

    for _, row in data.iterrows():
        chrom = row[0]
        start = row[1]
        end = row[2]

        for position, num in zip(range(start, end), row[3:]):
            expanded_data.append([chrom, start, end, position, num])

    expanded_df = pd.DataFrame(expanded_data, columns=['chrom', 'start', 'end', 'position', 'num'])

    file_name = os.path.basename(file_path).replace('_DNA_sequence.csv','_DNA_base.csv')
    output_path = os.path.join(output_dir, file_name)

    expanded_df.to_csv(output_path, index=False)
    print(f"{file_name}文件已保存{output_path}")

for file in file_list:
    process_file(file)
