import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

npz_file_path = "./resources/output/GM12878/CRE_matrix/chr1_cCRE_matrix.npz"
data = np.load(npz_file_path, allow_pickle=True)

print(f"keys in the npz file:{data.files}")
matrix = data["new_matrix"]

print(f"Matrix shape:{matrix.shape}")

df = pd.DataFrame(matrix)
output_path = "./resources/output/GM12878/CRE_matrix/chr1_cCRE_matrix.csv"
df.to_csv(output_path, index=False,header=False)
print(f"matrix has been saved to {output_path}")


# 指定可视化的区间 (例如，选择行列从100到200的子矩阵)
start_row, end_row = 100, 200
start_col, end_col = 100, 200

sub_matrix = matrix[start_row:end_row, start_col:end_col]

plt.figure(figsize=(10, 8))
sns.heatmap(sub_matrix, cmap="YlGnBu", xticklabels=False, yticklabels=False, square=True)

plt.title("matrix visualization")
plt.xlabel("genomic bins")
plt.ylabel("genomic bins")

output_image_path = "./resources/output/GM12878/figure/image.png"
plt.savefig(output_image_path, dpi=300)

plt.show()
print(f"image saved to {output_image_path}")
