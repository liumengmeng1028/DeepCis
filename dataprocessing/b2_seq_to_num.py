# 替换成如下：碱基映射到12345，填充值为0
import numpy as np
import os

DNA_file = "./resources/output/Panc1/Panc1_DNA.fa"
output_dir = "./resources/output/Panc1/encoded_DNA/"

base_to_num = {'A': 1, 'T': 2, 'C': 3, 'G': 4, 'N': 5}

def pad_sequences(sequences, target_lengh):
    '''
    将序列填充到目标长度，用0填充
    sequences:原始序列列表
    target_length:目标长度
    return:填充后的序列列表
    '''
    padded_sequences = []
    for seq in sequences:
        if len(seq) < target_lengh:
            # 用0填充到目标长度
            padded_seq = seq + '0' * (target_lengh - len(seq))
        elif len(seq) >target_lengh:
            # 截断到目标长度
            padded_seq = seq[:target_lengh]
        else:
            padded_seq = seq
        padded_sequences.append(padded_seq)
    return padded_sequences

def encode_sequences(sequences):
    '''
    将序列中的碱基编码为数字
    sequences:填充后的序列列表
    return:编码后的序列列表（numpy数组）
    '''
    encoded_sequences = []
    for seq in sequences:
        # 将碱基映射为数字，未知字符或填充字符映射为0
        encoded = [base_to_num.get(base, 0) for base in seq]
        encoded_sequences.append(encoded)
    return np.array(encoded_sequences)

# 读取fasta文件
with open(DNA_file, 'r') as f:
    lines = f.readlines()


chromosomes = ["chr1", "chr2", "chr3", "chr4", "chr5", "chr6", "chr7", "chr8", "chr9",
               "chr10", "chr11", "chr12", "chr13", "chr14", "chr15", "chr16", "chr17",
               "chr18", "chr19", "chr20", "chr21", "chr22", "chrX"]
# 初始化全局最大长度
global_max_length=0

# 第一次遍历：计算全局最大长度
for chrom in chromosomes:
    chrom_sequences = []

    # 提取当前染色体序列
    for i in range(0, len(lines), 2):
        header = lines[i].strip()
        sequence = lines[i+1].strip()

        current_chrom, region = header[1:].split(":")
        start, end = map(int, region.split("-"))

        if current_chrom == chrom:
            chrom_sequences.append(sequence)

    # 更新全局最大长度
    if chrom_sequences:
        chrom_max_length = max(len(seq) for seq in chrom_sequences)
        global_max_length = max(global_max_length, chrom_max_length)

print(f"\nGlobal max sequence length:{global_max_length}")

# 第二次遍历，填充和编码序列
for chrom in chromosomes:
    print(f"\nProcessing chromosome: {chrom}")

    chrom_regions = []  # 存储染色体区域信息
    chrom_sequences = []  # 存储序列

    # 提取当前染色体的序列
    for i in range(0, len(lines), 2):
        header = lines[i].strip()
        sequence = lines[i + 1].strip()

        # 解析头部信息
        current_chrom, region = header[1:].split(":")
        start, end = map(int, region.split("-"))

        if current_chrom == chrom:
            chrom_regions.append((chrom, start, end))  # 保存区域信息
            chrom_sequences.append(sequence)  # 保存序列

    # 使用全局最大长度填充序列
    padded_sequences = pad_sequences(chrom_sequences, global_max_length)

    # 编码序列
    chrom_encoded_sequences = encode_sequences(padded_sequences)

    # 合并编码信息与区域信息
    output_data = []
    for (chrom, start, end), encoded_seq in zip(chrom_regions, chrom_encoded_sequences):
        row = [chrom, start, end] + encoded_seq.tolist()
        output_data.append(row)

    # 保存为csv文件
    output_file = os.path.join(output_dir,f"Panc1_{chrom}_DNA_sequence.csv")
    np.savetxt(output_file, output_data, delimiter=',', fmt='%s')

    print(f"Finished processing chromosome:{chrom}")
