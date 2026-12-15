import pandas as pd

# 读取VISTA增强子数据
file_path = "./work/data/database/VISTA/VISTA_enhancer.txt"
data = pd.read_csv(file_path, sep='\t')
human_data = data[data['organism'] == 'Human'].copy()

enhancer_info = human_data[['coord', 'curation_status', 'bracket_hg38']].copy()

enhancer_info[['chr', 'start_end']] = enhancer_info['coord'].str.split(':', expand=True)
enhancer_info[['start', 'end']] = enhancer_info['start_end'].str.split('-', expand=True)

# 删除不需要的列
enhancer_info = enhancer_info.drop(columns=['start_end', 'coord'])

# 重新排列列顺序
enhancer_info = enhancer_info[['chr', 'start', 'end', 'curation_status', 'bracket_hg38']]

out_file_path = "./work/data/database/VISTA/VISTA_enhancer_output.txt"
enhancer_info.to_csv(out_file_path, sep='\t', index=False)

print(enhancer_info)
