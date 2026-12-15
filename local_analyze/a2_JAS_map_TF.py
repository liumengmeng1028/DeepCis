import pandas as pd

def parse_meme_motif_names(meme_file):
    motif_map = {}
    with open(meme_file, 'r') as f:
        for line in f:
            if line.startswith("MOTIF"):
                parts = line.strip().split()
                if len(parts) >= 3:
                    pattern_name = parts[1]
                    tf_name = parts[2]
                elif len(parts) == 2:
                    pattern_name = parts[1]
                    tf_name = "Unknown_TF"
                else:
                    continue
                motif_map[pattern_name] = tf_name
    return motif_map

meme_file = './tracks/output/JASPAR2024_CORE_non-redundant_pfms_meme/merged_motifs.meme'
motif_dict = parse_meme_motif_names(meme_file)
print(motif_dict)  # {'MA0001.3': 'AGL3', 'MA0002.3': 'Runx1',...}
print(len(motif_dict))

# fimo_file = "./tracks/output/cell/HeLaS3/analyze/fimo_results/fimo.txt"
# df_fimo = pd.read_csv(fimo_file, sep='\t')
# print(df_fimo)
# print(df_fimo.columns)
#
# df_fimo['TF_name'] = df_fimo['#pattern name'].map(motif_dict)
#
# df_fimo.to_csv("./tracks/output/cell/HeLaS3/analyze/fimo_results/fimo_with_tf_names.csv", index=False)
# print("Done!")
