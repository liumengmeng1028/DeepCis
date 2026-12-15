#!/bin/bash

BASE_DIR="./resources/output"
#CELL_LINES=("GM12878" "HCT116" "H1" "Panc1" "HeLaS3" "HepG2" "K562" "IMR90")
CELL_LINES=("IMR90")

for cell in "${CELL_LINES[@]}"; do
    input_cool="${BASE_DIR}/${cell}/hic/corrected_raw_matrix_2.cool"
    output_dir="${BASE_DIR}/${cell}/hic"
    output_cool="${output_dir}/${cell}_40kb.cool"

    echo "Processing $cell..."

    # 第一步：生成多分辨率文件（默认包含多个倍数的分辨率）
#    cooler zoomify "$input_cool" -o "${output_dir}/${cell}_multires.cool"


    # 第二步：提取40kb分辨率的矩阵保存为单独文件
    cooler cp "${output_dir}/${cell}_multires.cool::/resolutions/40000" "$output_cool"
done
