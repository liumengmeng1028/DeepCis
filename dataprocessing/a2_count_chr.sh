# 统计一个细胞系每个染色体的调控元件数量

input_file="./resources/output/GM12878/GM12878_DNA.bed"
awk '{counts[$1]++} END {for (chrom in counts) print chrom, counts[chrom]}' ${input_file}
echo "GM12878 finish!"

input_file="./resources/output/HepG2/HepG2_DNA.bed"
awk '{counts[$1]++} END {for (chrom in counts) print chrom, counts[chrom]}' ${input_file}
echo "HepG2 finish!"

input_file="./resources/output/IMR90/IMR90_DNA.bed"
awk '{counts[$1]++} END {for (chrom in counts) print chrom, counts[chrom]}' ${input_file}
echo "IMR90 finish!"

input_file="./resources/output/K562/K562_DNA.bed"
awk '{counts[$1]++} END {for (chrom in counts) print chrom, counts[chrom]}' ${input_file}
echo "K562 finish!"

input_file="./resources/output/H1/H1_DNA.bed"
awk '{counts[$1]++} END {for (chrom in counts) print chrom, counts[chrom]}' ${input_file}
echo "H1 finish!"

input_file="./resources/output/HCT116/HCT116_DNA.bed"
awk '{counts[$1]++} END {for (chrom in counts) print chrom, counts[chrom]}' ${input_file}
echo "HCT116 finish!"

input_file="./resources/output/HeLaS3/HeLaS3_DNA.bed"
awk '{counts[$1]++} END {for (chrom in counts) print chrom, counts[chrom]}' ${input_file}
echo "HeLaS3 finish!"
