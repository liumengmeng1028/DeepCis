#!/bin/bash

INPUT_DIR="./inputs/output"
RES=10000
RES_KB=$((RES / 1000))

CELL_LINES=("GM12878" "K562" "HepG2" "HeLaS3" "HCT116")

for CELL in "${CELL_LINES[@]}"; do
    HIC_DIR="${INPUT_DIR}/${CELL}/hic"
    INPUT_FILE="${HIC_DIR}/${CELL}_${RES_KB}kb.cool"
    OUTPUT_FILE="${HIC_DIR}/${CELL}_${RES_KB}kb.h5"

    if [[ ! -f "$INPUT_FILE" ]]; then
        echo "未找到文件：$INPUT_FILE"
        continue
    fi

    echo "[处理中] $INPUT_FILE -> $OUTPUT_FILE"
#    hicConvertFormat -m "$INPUT_FILE" --inputFormat cool --outputFormat h5 -o "$OUTPUT_FILE" --resolutions "$RES"
    hicConvertFormat -m "$INPUT_FILE" --inputFormat cool --outputFormat h5 -o "$OUTPUT_FILE"

    if [[ $? -eq 0 ]]; then
        echo "[完成] 输出文件: $OUTPUT_FILE"
    else
        echo "[错误] 转换失败：$INPUT_FILE"
    fi

done
