# 提取详细RNA_detail的表达值
import os

import os.path
import pandas as pd
import glob

# 定义文件夹路径
folder = "./inputs/data/RNA/Panc1/RNA_detail/"


# 定义函数处理RNA数据
def process_folder(folder_path):
    # 获取文件夹中所有 TSV 文件
    file_paths = glob.glob(folder_path + "*.tsv")

    # 初始化一个空 DataFrame
    combined_df = pd.DataFrame()

    # 文件计数器（用于命名列后缀）
    file_counter = 1

    for file_path in file_paths:
        # 读取 TSV 文件
        df = pd.read_csv(file_path, sep="\t")

        # 按基因汇总表达值
        gene_expression = df.groupby(["gene_id"])[["TPM"]].sum().reset_index()

        # 提取文件名
        file_name = os.path.basename(file_path)  # 会提取路径中的文件名部分
        # 去掉扩展名
        file_base_name = os.path.splitext(file_name)[0]

        gene_expression.rename(columns={"TPM":f"tpm_{file_base_name}"}, inplace=True)

        # 如果 combined_df 是空的，直接赋值
        if combined_df.empty:
            combined_df = gene_expression
        else:
            # 按 gene_id 合并重复
            combined_df = combined_df.merge(gene_expression, on="gene_id", how="outer")

        # 文件计数器加 1
        file_counter += 1

    # 返回处理后的 DataFrame
    return combined_df

rna_expression = process_folder(folder)

# 保存最终结果为 TSV 文件
rna_expression.to_csv("./inputs/data/RNA/Panc1/RNA_detail.csv", index=False)
print("基因表达值已保存")
