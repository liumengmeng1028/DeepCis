#!/bin/bash

cell_lines=("GM12878" "H1" "HCT116" "HeLaS3" "HepG2" "K562" "IMR90")
for cell in "${cell_lines[@]}"
do
    motif_db="./work/output/analyze/fimo/${cell}/${cell}_filtered_merged_motifs.meme"
    input_dir="./inputs/output/${cell}"
    output_dir="./work/output/analyze/fimo/${cell}"
    input_file="${input_dir}/${cell}_DNA.fa"

    echo "Processing $cell..."

    mkdir -p "$output_dir"

    # 运行FIMO
    fimo --oc "$output_dir" --verbosity 1 "$motif_db" "$input_file"

    echo "Finished $cell, results in $output_dir"
done

echo "All done!"
