# 提取顺式调控元件对应的DNA序列
reference_genome=./resources/reference/hg38/GRCh38.p12.genome.fa
DNA_region=./resources/output/H1/H1_DNA.bed
output_sequence=./resources/output/H1/H1_DNA.fa

bedtools getfasta -fi $reference_genome -bed $DNA_region -fo $output_sequence
echo "H1 finish!"

DNA_region=./resources/output/HCT116/HCT116_DNA.bed
output_sequence=./resources/output/HCT116/HCT116_DNA.fa

bedtools getfasta -fi $reference_genome -bed $DNA_region -fo $output_sequence
echo "HCT116 finish!"

DNA_region=./resources/output/HeLa-S3/HeLa-S3_DNA.bed
output_sequence=./resources/output/HeLa-S3/HeLa-S3_DNA.fa

bedtools getfasta -fi $reference_genome -bed $DNA_region -fo $output_sequence
echo "HeLa-S3 finish!"
