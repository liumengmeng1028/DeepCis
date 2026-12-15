#!/bin/bash

# 输入文件所在路径
input_dir="./work/data/database/dbSUPER/hg19/"
# 输出文件保存路径
output_dir="./work/data/database/dbSUPER/hg38/"
# liftOver 链接文件
chain_file="./inputs/soft/hg19ToHg38.over.chain"

mkdir -p "$output_dir"

# 输入文件列表
files=("GM12878.bed" "K562.bed" "HepG2.bed" "HCT116.bed")

for file in "${files[@]}"; do
    input_file="$input_dir$file"
    output_file="$output_dir${file/.bed/_hg38.bed}"
    unmapped_file="$output_dir${file/.bed/_unmapped.bed}"

    # 使用 liftOver 进行坐标转换
    liftOver "$input_file" "$chain_file" "$output_file" "$unmapped_file"

    # 检查转换是否成功
    if [ $? -eq 0 ]; then
        echo "$file 转换成功：$output_file"
    else
        echo "$file 转换失败，请检查错误日志。"
    fi

done
