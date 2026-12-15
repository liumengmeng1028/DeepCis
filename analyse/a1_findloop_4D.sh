#!/bin/bash

JUICER_JAR="./resources/software/juicer/juicer-1.6/CPU/common/juicer_tools.jar"
INPUT_BASE="./resources/data"
OUTPUT_BASE="./resources/output"
RESOLUTION=10000
THREADS=8

# 要处理的细胞系列表
CELL_LINES=("H1" "HCT116" "HeLaS3")

for CELL in "${CELL_LINES[@]}"; do
    INPUT_FILE="${INPUT_BASE}/${CELL}/hic/${CELL}.hic"
    OUTPUT_DIR="${OUTPUT_BASE}/${CELL}/analyze/loop"

    if [[ ! -f "$INPUT_FILE" ]]; then
      echo "未找到文件： $INPUT_FILE,跳过 $CELL"
      continue
    fi

    mkdir -p "$OUTPUT_DIR"

    echo "正在处理 $CELL"

    java -jar "$JUICER_JAR" hiccups \
        --cpu \
        --threads $THREADS \
        -r $RESOLUTION \
        "$INPUT_FILE" \
        "$OUTPUT_DIR"

    if [[ $? -eq 0 ]]; then
        echo "$CELL 处理完成，结果保存至 $OUTPUT_DIR"
    else
        echo "$CELL 处理失败"
    fi
done
