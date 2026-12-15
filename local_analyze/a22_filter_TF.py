import pandas as pd
from openpyxl import load_workbook

# 读取 Excel 文件中的所有工作表
file_path = './tracks/DATA/TF.csv'

df =pd.read_csv(file_path)
print(len(df))

unique_target_count =df.groupby('Biosample term name')['Experiment target'].nunique()
print(unique_target_count)

unique_target = df.groupby('Biosample term name')['Experiment target'].unique()
print(unique_target)

df = df[~df['Output type'].isin(['alignments', 'conservative IDR thresholded peaks', 'IDR ranked peaks',
                                 'optimal IDR thresholded peaks', 'peaks and background as input for IDR',
                                 'unfiltered alignments', 'signal', 'validation'])]
df = df[~df['File format'].isin(['bed broadPeak'])]
df = df[~df['File analysis status'].isin(['archived'])]

unique_target_count =df.groupby('Biosample term name')['Experiment target'].nunique()
print(unique_target_count)

unique_target = df.groupby('Biosample term name')['Experiment target'].unique()
print(unique_target)

# 根据 Biosample term name 和 Experiment target 分组
grouped = df.groupby(['Biosample term name', 'Experiment target'])

keep_targets = {
    'H1': {'BCL11A-human'},
    'K562': {'ZNF146-human'}
}

# 定义一个新 DataFrame 用于存放处理后的结果
final_df = pd.DataFrame()

for (biosample, target), group in grouped:
    # 如果当前组是需要保留的组之一，不做任何删除
    if biosample in keep_targets and target in keep_targets[biosample]:
        final_df = pd.concat([final_df, group])
        continue

    if len(group) > 6:  # 如果 Experiment target 组的数量大于 6
        # 删除 Biological replicate(s) 列为 1, 2, 3, 4, 5 的行
        group = group[~group['Biological replicate(s)'].isin(['1', '2', '3', '4', '5', '6', '7'])]
    final_df = pd.concat([final_df, group])
final_unique_target_count =final_df.groupby('Biosample term name')['Experiment target'].nunique()
print(final_unique_target_count)

final_unique_target = final_df.groupby('Biosample term name')['Experiment target'].unique()
print(final_unique_target)

# 将结果转换为 DataFrame
final_unique_target_df = final_unique_target.reset_index()
final_unique_target_df.columns = ['Biosample term name', 'Experiment targets']
final_unique_target_df['Experiment targets'] = final_unique_target_df['Experiment targets'].apply(lambda x: ','.join([target.replace('-human', '') for target in x]))
final_unique_target_df.to_csv('./tracks/DATA/final_unique_target.csv', index=False)

# 比较丢失的 unique targets
missing_targets = {}

for biosample in unique_target.keys():
    original_targets = set(unique_target[biosample])
    filtered_targets = set(final_unique_target.get(biosample, []))
    missing = original_targets - filtered_targets
    if missing:
        missing_targets[biosample] = missing

# 打印丢失的 targets
print("Missing unique targets:")
print(missing_targets)

final_df.to_csv(file_path, index=False)
print(len(final_df))
