#!/bin/bash

# 挖掘motif
cell_lines=("GM12878" "H1" "HCT116" "Panc1" "IMR90" "K562" "HepG2" "HeLaS3")

genome="hg38"

base_dir="./resources/output"

# 从头挖掘所有motif
#for cell in "${cell_lines[@]}"
#do
#    bed_file="${base_dir}/${cell}/${cell}_DNA.bed"
#    output_dir="${base_dir}/${cell}/analyze/homer"
#    motif_file="${output_dir}/homerMotifs.all.motifs"
#
#    echo "Running motif discovery for $cell..."
#
#    mkdir -p "$output_dir"
#
#     挖掘motif
#     findMotifsGenome.pl "$bed_file" "$genome" "$output_dir" -size given
#
#    echo "Finished $cell.Results saved in $output_dir"
#done
#echo "All cell lines done!"

# 给motif注释
#for cell in "${cell_lines[@]}"
#do
#    bed_file="${base_dir}/${cell}/${cell}_DNA.bed"
#    output_dir="${base_dir}/${cell}/analyze/homer"
#    motif_file="${output_dir}/homerMotifs.all.motifs"
#
#    # 新增步骤：提取motif在原元件上的位置
#    echo "Annotating motif positions for $cell..."
#
#    # 输出包含motif位置信息的完整表格
#    annotatePeaks.pl "$bed_file" "$genome" \
#        -m "$motif_file" \
#        > "${output_dir}/motif_annotations.tab"
#
#    # 提取每个motif的实际染色体位置 (BED格式)
#    annotatePeaks.pl "$bed_file" "$genome" \
#        -m "$motif_file" \
#        -mbed "${output_dir}/motif_locations.bed"
#done

# 区分已知和未知motif
for cell in "${cell_lines[@]}"
do
    homer_dir="${base_dir}/${cell}/analyze/homer"
    motif_file="${homer_dir}/homerMotifs.all.motifs"

    # 创建输出目录结构
    mkdir -p "${homer_dir}/known_motifs"
    mkdir -p "${homer_dir}/denovo_motifs"

    known_out="${homer_dir}/known_motifs/homerMotifs.motifs_known.tsv"
    denovo_out="${homer_dir}/denovo_motifs/homerMotifs.motifs_denovo.tsv"

    # 清空输出文件
    > "$known_out"
    > "$denovo_out"

    # 分块写入
    awk -v known="$known_out" -v denovo="$denovo_out" '
    BEGIN { out = "" }
    /^>/ {
        if (out != "") print out >> current_file;
        out = $0;
        if ($0 ~ /\(known/) {
            current_file = known
        } else {
            current_file = denovo
        }
        next
    }
    {
        out = out "\n" $0
    }
    END {
        if (out != "") print out >> current_file
    }' "$motif_file"

    # 提取位置
    for type in known denovo; do
        motif_tsv="${homer_dir}/${type}_motifs/homerMotifs.motifs_${type}.tsv"
        out_bed="${homer_dir}/${type}_motifs/${cell}_${type}_motifs.bed"

        annotatePeaks.pl "${base_dir}/${cell}/${cell}_DNA.bed" hg38 \
            -m "$motif_tsv" -mbed "$out_bed"
    done

    # 汇总
    echo -e "Cell Line\tKnown Motifs\tDe Novo Motifs" > "${homer_dir}/motif_summary.txt"
    known_count=$(grep -c "^>" "$known_out")
    denovo_count=$(grep -c "^>" "$denovo_out")
    echo -e "${cell}\t${known_count}\t${denovo_count}" >> "${homer_dir}/motif_summary.txt"
done

echo "All cell lines processed! Known and de novo motifs separated and located."
