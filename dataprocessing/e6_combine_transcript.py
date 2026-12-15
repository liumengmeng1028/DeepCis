# 合并所有转录本
import os.path
import pandas as pd
import glob
#
# # 定义文件夹路径
# folder_brief = "./inputs/data/RNA/IMR90/gene/RNA_brief/"
#
#
# # 定义函数处理RNA 数据
# def process_folder_brief(folder_path):
#     # 获取文件夹中所有 TSV 文件
#     file_paths = glob.glob(folder_path + "*.tsv")
#
#     # 初始化一个空 DataFrame
#     combined_df_brief = pd.DataFrame()
#
#     for file_path in file_paths:
#         # 读取 TSV 文件
#         df = pd.read_csv(file_path, sep="\t")
#         print(df)
#
#         # 提取target和tpm列
#
#         df["transcript_id"] = df["target_id"].str.split("|").str[0]
#         df["gene_id"] = df["target_id"].str.split("|").str[1]  # 提取 gene_id（ENSG 格式）
#         df["gene_name"] = df["target_id"].str.split("|").str[5]
#
#         # 提取文件名
#         file_name = os.path.basename(file_path)  # 会提取路径中的文件名部分
#         # 去掉扩展名
#         file_base_name = os.path.splitext(file_name)[0]
#         df = df[["transcript_id", "gene_id", "gene_name", "tpm"]]
#         df.rename(columns={"tpm": f"tpm_{file_base_name}"}, inplace=True)
#
#         # 根据transcript_id合并数据
#         if combined_df_brief.empty:
#             combined_df_brief = df
#         else:
#             combined_df_brief = pd.merge(combined_df_brief, df, on=["transcript_id", "gene_id", "gene_name"], how="inner")
#
#     combined_df_brief.to_csv("./inputs/data/RNA/IMR90/transcript/transcript_RNA_brief.csv", index=False)
#     print("combined_df_brief finished!")
#
# # 定义文件夹路径
# folder_detail = "./inputs/data/RNA/IMR90/gene/RNA_detail/"
#
# # 定义函数处理RNA数据
# def process_folder_detail(folder_path):
#     # 获取文件夹中所有 TSV 文件
#     file_paths = glob.glob(folder_path + "*.tsv")
#
#     # 初始化一个空 DataFrame
#     combined_df_detail = pd.DataFrame()
#
#     for file_path in file_paths:
#         # 读取 TSV 文件
#         df = pd.read_csv(file_path, sep="\t")
#         df = df[["transcript_id", "TPM"]]
#         print(df)
#
#         # 提取文件名
#         file_name = os.path.basename(file_path)  # 会提取路径中的文件名部分
#         # 去掉扩展名
#         file_base_name = os.path.splitext(file_name)[0]
#
#         df.rename(columns={"TPM": f"tpm_{file_base_name}"}, inplace=True)
#
#         # 根据transcript_id合并数据
#         if combined_df_detail.empty:
#             combined_df_detail = df
#         else:
#             combined_df_detail = pd.merge(combined_df_detail, df, on="transcript_id", how="inner")
#
#     combined_df_detail.to_csv("./inputs/data/RNA/IMR90/transcript/transcript_RNA_detail.csv", index=False)
#     print("combined_df_detail finished!")
#
# def merge_brief_and_detail(brief_file, detail_file, output_file):
#     # 读取 brief 文件
#     df_brief = pd.read_csv(brief_file)
#
#     # 读取 detail 文件
#     df_detail = pd.read_csv(detail_file)
#
#     # 根据 transcript_id 合并两个 DataFrame
#     merged_df = pd.merge(df_brief, df_detail, on="transcript_id", how="inner")
#
#     # 保存合并后的 DataFrame 到 CSV 文件
#     merged_df.to_csv(output_file, index=False)
#     print(f"Merged file saved to {output_file}")
#
# process_folder_brief(folder_brief)
# process_folder_detail(folder_detail)
#
# # 定义文件路径
# brief_file = "./inputs/data/RNA/IMR90/transcript/transcript_RNA_brief.csv"
# detail_file = "./inputs/data/RNA/IMR90/transcript/transcript_RNA_detail.csv"
# output_file = "./inputs/data/RNA/IMR90/transcript/transcript_RNA_combined.csv"
#
# # 合并文件
# merge_brief_and_detail(brief_file, detail_file, output_file)

# 读取CSV文件
df = pd.read_csv("./inputs/data/RNA/IMR90/transcript/transcript_RNA_combined.csv")
# 找出所有以'tpm_'开头的列
tpm_cols = [col for col in df.columns if col.startswith("tpm_")]
# 计算每一行这些列的平均值，忽略缺失值
df["transcript_average"] = df[tpm_cols].mean(axis=1)
# 保存或查看结果
print(df.head())
# 如果需要保存回文件
df.to_csv("./inputs/data/RNA/IMR90/transcript/transcript_RNA_combined.csv", index=False)
