#!/bin/bash

INPUT_ROOT="./inputs/output"
RESOLUTION="40kb"
TAD_PARAMS="--minDepth 160000 --maxDepth 400000 --step 40000 --thresholdComparisons 0.01 --delta 0.01 --correctForMultipleTesting fdr -p 8"
#TAD_PARAMS="--thresholdComparisons 0.01 --delta 0.01 --correctForMultipleTesting fdr -p 8"

CELL_LINES=("GM12878" "HepG2" "K562" "HCT116" "HeLaS3" "IMR90" "H1")

for CELL in "${CELL_LINES[@]}"; do
    echo "处理细胞系: $CELL"

    HIC_DIR="${INPUT_ROOT}/${CELL}/hic"
    INPUT_FILE="${HIC_DIR}/${CELL}_${RESOLUTION}.h5"
    OUTPUT_DIR="./work/output/analyze/tad_result/${CELL}"
    OUT_PREFIX="${OUTPUT_DIR}/${CELL}_${RESOLUTION}_TAD_min4_max10_step1"

    if [[ ! -f "$INPUT_FILE" ]]; then
        echo "未找到文件: $INPUT_FILE，跳过"
        continue
    fi

    mkdir -p "$OUTPUT_DIR"
    echo "运行 hicFindTADs: 输入文件 $INPUT_FILE -> 输出目录 $OUTPUT_DIR"

    hicFindTADs -m "$INPUT_FILE" \
                --outPrefix "$OUT_PREFIX" \
                $TAD_PARAMS

    if [[ $? -eq 0 ]]; then
        echo "成功: ${CELL} 的 TAD 分析完成，结果保存在 $OUT_PREFIX.*"
    else
        echo "错误: ${CELL} 的 hicFindTADs 执行失败"
    fi

done

## --minDepth 左侧和右侧的每个Hi-C bin上要考虑的最小窗口长度（以bp为单位）。此数字应至少为Hi-C矩阵的bin大小的3倍大。--maxDepth 左侧和右侧的切点处要考虑的最大窗口长度（以bp为单位）。该数字应为Hi-C矩阵的bin大小的6-10倍左右。
#for FILE in "${FILES[@]}"; do
#    hicFindTADs -m "${INPUT_DIR}/${FILE}" --outPrefix GM12878_TAD --minDepth 30000 --maxDepth 300000 --step 10000 --correctForMultipleTesting fdr -p 8
#done
