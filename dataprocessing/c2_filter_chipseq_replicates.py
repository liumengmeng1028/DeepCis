# 这一步获取要用到的chip-seq值
import pandas as pd
import os

# 定义文件夹路径
data_dirs = {
    'ATAC': './resources/output/Panc1/ATAC/',
    'CTCF': './resources/output/Panc1/CTCF/',
    'DNase': './resources/output/Panc1/DNase/',
    'EP300': './resources/output/Panc1/EP300/',
    'H2AFZ': './resources/output/Panc1/H2AFZ/',
    'H3K27ac': './resources/output/Panc1/H3K27ac/',
    'H3K27me3': './resources/output/Panc1/H3K27me3/',
    'H3K36me3':'./resources/output/Panc1/H3K36me3/',
    'H3K4me1': './resources/output/Panc1/H3K4me1/',
    'H3K4me2': './resources/output/Panc1/H3K4me2/',
    'H3K4me3': './resources/output/Panc1/H3K4me3/',
    'H3K79me2': './resources/output/Panc1/H3K79me2/',
    'H3K9ac': './resources/output/Panc1/H3K9ac/',
    'H3K9me3': './resources/output/Panc1/H3K9me3/',
    'H4K20me1': './resources/output/Panc1/H4K20me1/',
    'POLR2A': './resources/output/Panc1/POLR2A/',
    'POLR2AphosphoS5': './resources/output/Panc1/POLR2AphosphoS5/',
}

# 获取目录下所有的染色体文件并排序
file_dict = {}
for key, dir_path in data_dirs.items():
    files = sorted([f for f in os.listdir(dir_path) if f.endswith('.csv')], key=lambda x:x.split('_')[1])
    file_dict[key] = files

# 检查文件数量是否一致
file_counts = {key: len(files) for key, files in file_dict.items()}
if len(set(file_counts.values())) > 1:
    error_msg = "文件数量不一致!\n"
    for key, count in file_counts.items():
        error_msg += f"- {key}: {count} 个文件\n"
    raise ValueError(error_msg)

# # GM12878
# signal_columns = {
#     'ATAC': 'signal_ENCFF603BJO.bigWig',
#     'CTCF': 'signal_ENCFF644EEX.bigWig',
#     'DNase': 'mean_signal',
#     'EP300': 'mean_signal',
#     'H2AFZ': 'signal_ENCFF935EGN.bigWig',
#     'H3K27ac': 'signal_ENCFF469WVA.bigWig',
#     'H3K27me3': 'signal_ENCFF919DOR.bigWig',
#     'H3K36me3': 'signal_ENCFF380LZI.bigWig',
#     'H3K4me1': 'signal_ENCFF564KBE.bigWig',
#     'H3K4me2': 'signal_ENCFF627OKN.bigWig',
#     'H3K4me3': 'signal_ENCFF287HAO.bigWig',
#     'H3K79me2': 'signal_ENCFF931USZ.bigWig',
#     'H3K9ac': 'signal_ENCFF599TRR.bigWig',
#     'H3K9me3':'signal_ENCFF683HCZ.bigWig',
#     'H4K20me1':'signal_ENCFF479XIQ.bigWig',
#     'POLR2A': 'mean_signal',
#     'POLR2AphosphoS5': 'mean_signal'
# }
# # HepG2
# signal_columns = {
#     'ATAC': 'signal_ENCFF645OHB.bigWig',
#     'CTCF': 'signal_ENCFF841SRT.bigWig',
#     'DNase': 'mean_signal',
#     'EP300': 'mean_signal',
#     'H2AFZ': 'signal_ENCFF253PND.bigWig',
#     'H3K27ac': 'signal_ENCFF022TZG.bigWig',
#     'H3K27me3': 'signal_ENCFF437XHN.bigWig',
#     'H3K36me3': 'signal_ENCFF247LOP.bigWig',
#     'H3K4me1': 'signal_ENCFF576YVM.bigWig',
#     'H3K4me2': 'signal_ENCFF057BKO.bigWig',
#     'H3K4me3': 'signal_ENCFF500VAH.bigWig',
#     'H3K79me2': 'signal_ENCFF655XBP.bigWig',
#     'H3K9ac': 'signal_ENCFF040RHK.bigWig',
#     'H3K9me3':'signal_ENCFF754ROM.bigWig',
#     'H4K20me1':'signal_ENCFF330AIV.bigWig',
#     'POLR2A': 'mean_signal',
#     'POLR2AphosphoS5': 'mean_signal'
# }
# # IMR90
# signal_columns = {
#     'ATAC': 'signal_ENCFF282RNO.bigWig',
#     'CTCF': 'signal_ENCFF105FHL.bigWig',
#     'DNase': 'mean_signal',
#     'EP300': 'mean_signal',
#     'H2AFZ': 'signal_ENCFF859KTR.bigWig',
#     'H3K27ac': 'signal_ENCFF699OAR.bigWig',
#     'H3K27me3': 'signal_ENCFF366BVS.bigWig',
#     'H3K36me3': 'signal_ENCFF519FHW.bigWig',
#     'H3K4me1': 'signal_ENCFF221MJG.bigWig',
#     'H3K4me2': 'signal_ENCFF993MGL.bigWig',
#     'H3K4me3': 'signal_ENCFF376ZIM.bigWig',
#     'H3K79me2': 'signal_ENCFF050ZTH.bigWig',
#     'H3K9ac': 'signal_ENCFF355BSW.bigWig',
#     'H3K9me3':'signal_ENCFF066MEE.bigWig',
#     'H4K20me1':'signal_ENCFF295EWC.bigWig',
#     'POLR2A': 'mean_signal',
#     'POLR2AphosphoS5': 'mean_signal'
# }
# # K562
# signal_columns = {
#     'ATAC': 'signal_ENCFF102ARJ.bigWig',
#     'CTCF': 'signal_ENCFF682MFJ.bigWig',
#     'DNase': 'mean_signal',
#     'EP300': 'mean_signal',
#     'H2AFZ': 'signal_ENCFF621DJP.bigWig',
#     'H3K27ac': 'signal_ENCFF381NDD.bigWig',
#     'H3K27me3': 'signal_ENCFF139KZL.bigWig',
#     'H3K36me3': 'signal_ENCFF347YYH.bigWig',
#     'H3K4me1': 'signal_ENCFF607SUJ.bigWig',
#     'H3K4me2': 'signal_ENCFF959YJV.bigWig',
#     'H3K4me3': 'signal_ENCFF911JVK.bigWig',
#     'H3K79me2': 'signal_ENCFF544AVW.bigWig',
#     'H3K9ac': 'signal_ENCFF286WRJ.bigWig',
#     'H3K9me3':'signal_ENCFF601JGK.bigWig',
#     'H4K20me1':'signal_ENCFF605FAF.bigWig',
#     'POLR2A': 'mean_signal',
#     'POLR2AphosphoS5': 'mean_signal'
# }
# Panc1
signal_columns = {
    'ATAC': 'signal_ENCFF757YRZ.bigWig',
    'CTCF': 'signal_ENCFF004ITE.bigWig',
    'DNase': 'mean_signal',
    'EP300': 'mean_signal',
    'H2AFZ': 'mean_signal',
    'H3K27ac': 'signal_ENCFF493AZX.bigWig',
    'H3K27me3': 'signal_ENCFF080YJR.bigWig',
    'H3K36me3': 'signal_ENCFF754CHS.bigWig',
    'H3K4me1': 'signal_ENCFF312AFB.bigWig',
    'H3K4me2': 'mean_signal',
    'H3K4me3': 'signal_ENCFF860FUS.bigWig',
    'H3K79me2': 'mean_signal',
    'H3K9ac': 'mean_signal',
    'H3K9me3':'signal_ENCFF501TAO.bigWig',
    'H4K20me1':'mean_signal',
    'POLR2A': 'mean_signal',
    'POLR2AphosphoS5': 'signal_ENCFF198YPS.bigWig'
}
# # H1
# signal_columns = {
#     'ATAC': 'mean_signal',
#     'CTCF': 'signal_ENCFF332TNJ.bigWig',
#     'DNase': 'mean_signal',
#     'EP300': 'signal_ENCFF988PWB.bigWig',
#     'H2AFZ': 'signal_ENCFF296IBP.bigWig',
#     'H3K27ac': 'signal_ENCFF919FBG.bigWig',
#     'H3K27me3': 'signal_ENCFF380KPI.bigWig',
#     'H3K36me3': 'signal_ENCFF370UNF.bigWig',
#     'H3K4me1': 'signal_ENCFF396RXV.bigWig',
#     'H3K4me2': 'signal_ENCFF369HAA.bigWig',
#     'H3K4me3': 'signal_ENCFF255CGD.bigWig',
#     'H3K79me2': 'signal_ENCFF817JEQ.bigWig',
#     'H3K9ac': 'signal_ENCFF295SME.bigWig',
#     'H3K9me3':'signal_ENCFF350QBK.bigWig',
#     'H4K20me1':'signal_ENCFF613HTY.bigWig',
#     'POLR2A': 'signal_ENCFF933YTR.bigWig',
#     'POLR2AphosphoS5': 'signal_ENCFF093YDV.bigWig'
# }
# # HCT116
# signal_columns = {
#     'ATAC': 'signal_ENCFF259PSA.bigWig',
#     'CTCF': 'signal_ENCFF388PVO.bigWig',
#     'DNase': 'mean_signal',
#     'EP300': 'mean_signal',
#     'H2AFZ': 'signal_ENCFF863EHT.bigWig',
#     'H3K27ac': 'signal_ENCFF169MCH.bigWig',
#     'H3K27me3': 'signal_ENCFF717ZKL.bigWig',
#     'H3K36me3': 'signal_ENCFF540FPB.bigWig',
#     'H3K4me1': 'signal_ENCFF337BPL.bigWig',
#     'H3K4me2': 'signal_ENCFF693HVA.bigWig',
#     'H3K4me3': 'signal_ENCFF649ZLF.bigWig',
#     'H3K79me2': 'signal_ENCFF631DLM.bigWig',
#     'H3K9ac': 'signal_ENCFF743PJP.bigWig',
#     'H3K9me3':'signal_ENCFF254TIW.bigWig',
#     'H4K20me1':'signal_ENCFF349NQI.bigWig',
#     'POLR2A': 'signal_ENCFF802CGI.bigWig',
#     'POLR2AphosphoS5': 'signal_ENCFF855XPI.bigWig'
# }
# # HeLa-S3
# signal_columns = {
#     'ATAC': 'mean_signal',
#     'CTCF': 'signal_ENCFF179RSE.bigWig',
#     'DNase': 'mean_signal',
#     'EP300': 'signal_ENCFF541JEL.bigWig',
#     'H2AFZ': 'signal_ENCFF441QMQ.bigWig',
#     'H3K27ac': 'signal_ENCFF658XKZ.bigWig',
#     'H3K27me3': 'signal_ENCFF094TNZ.bigWig',
#     'H3K36me3': 'signal_ENCFF157RUQ.bigWig',
#     'H3K4me1': 'signal_ENCFF860GGZ.bigWig',
#     'H3K4me2': 'signal_ENCFF648MSR.bigWig',
#     'H3K4me3': 'signal_ENCFF460QIU.bigWig',
#     'H3K79me2': 'signal_ENCFF523XAV.bigWig',
#     'H3K9ac': 'signal_ENCFF601MHG.bigWig',
#     'H3K9me3':'signal_ENCFF658AOG.bigWig',
#     'H4K20me1':'signal_ENCFF116YMZ.bigWig',
#     'POLR2A': 'signal_ENCFF193YCT.bigWig',
#     'POLR2AphosphoS5': 'signal_ENCFF738UXP.bigWig'
# }


# 定义函数来检查前四列是否相同
def check_first_four_columns(*dataframes):
    first_four_columns = [df.iloc[:, :4] for df in dataframes]
    return all(first_four_columns[0].equals(df) for df in first_four_columns[1:])

# 遍历染色体文件
for files in zip(*file_dict.values()):
    # 提取染色体编号
    chrom = files[0].split('_')[1]

    # 读取所有数据文件
    dataframe = {}
    for key, file in zip(file_dict.keys(), files):
        df = pd.read_csv(os.path.join(data_dirs[key], file))
        dataframe[key] = df

    # 检查前四列是否相同
    if not check_first_four_columns(*dataframe.values()):
        print(f"Warning: The first four columns don't match for {chrom}")
        continue


    # 提取信号列
    signal_data = {}
    for key, df in dataframe.items():
        signal_data[key] = df[signal_columns[key]]

    # 合并前四列和信号列
    merged_df = pd.concat([dataframe['ATAC'].iloc[:, :4]] + list(signal_data.values()), axis=1)

    # 给新列命名
    merged_df.columns = list(dataframe['ATAC'].columns[:4]) + [f"{key}_signal" for key in signal_data.keys()]

    # 填充空值为 0
    merged_df = merged_df.fillna(0)

    merged_df.to_csv(f'./resources/output/Panc1/merged/merged_{chrom}_signals.csv', index=False)

    print(f'{chrom} processed successfully!')

print("All chrom finished!")
