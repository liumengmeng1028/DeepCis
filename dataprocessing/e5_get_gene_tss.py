# 获取基因的TSS
import pandas as pd
def extract_tss_from_gtf(gtf_file):
    tss_list = []

    with open(gtf_file, "r") as f:
        for line in f:
            if line.startswith("#"):
                continue
            fields = line.strip().split("\t")
            if fields[2] == "transcript":
                chrom = fields[0]
                start = int(fields[3])
                end = int(fields[4])
                strand = fields[6]
                attributes = fields[8]

                gene_id = attributes.split('gene_id "')[1].split('"')[0]
                transcript_id = attributes.split('transcript_id "' )[1].split('"')[0]

                # 计算TSS
                tss = start if strand == "+" else end

                # 保存信息
                tss_list.append([gene_id, transcript_id, chrom, tss, strand, start, end])


    tss_df = pd.DataFrame(tss_list, columns=["gene_id", "transcript_id", "chrom", "tss", "strand","start", "end"])
    return tss_df

# 加载GTF
gtf = "./inputs/data/reference/hg38/gencode.v29.annotation.gtf"
tss_data = extract_tss_from_gtf(gtf)
tss_data.to_csv("./inputs/data/reference/hg38/global_transcript_tss.csv", sep=",", index=False)

transcript_expr_df = pd.read_csv("./inputs/data/RNA/HepG2/transcript/transcript_RNA_combined.csv", sep=",")
transcript_expr_df.columns = [col.strip() for col in transcript_expr_df.columns]

print(transcript_expr_df.columns)  # Index(['transcript_id,tpm_ENCFF201ROL,tpm_ENCFF741PAY,tpm_ENCFF753FFS,
# tpm_ENCFF783CHM,tpm_ENCFF851ZNN,tpm_ENCFF891RHZ,tpm_ENCFF150FKV,tpm_ENCFF448VCF,tpm_ENCFF461CEJ,tpm_ENCFF485OUK,tpm_ENCFF673WNZ,tpm_ENCFF686DPK,average'], dtype='object')
print("表达文件列名：")
print(transcript_expr_df.columns.tolist())

tss_data = pd.read_csv("./inputs/data/reference/hg38/global_transcript_tss.csv",sep=",")
print(tss_data.columns)  # Index(['gene_id', 'transcript_id', 'chrom', 'tss', 'strand', 'start', 'end'], dtype='object')

transcript_expr_df = transcript_expr_df.drop(columns=['gene_id'], errors='ignore')
merged_df = tss_data.merge(transcript_expr_df, on='transcript_id', how='inner')
merged_df["transcript_average"] = pd.to_numeric(merged_df["transcript_average"], errors="coerce")

# 选取每个基因中表达量最大的转录本对应的TSS
best_tss = merged_df.loc[merged_df.groupby("gene_id")["transcript_average"].idxmax(), ["gene_id", "transcript_id", "chrom", "tss", "strand", "transcript_average"]]
print(best_tss['transcript_average'].dtype)

gene_expr_df = pd.read_csv("./inputs/data/RNA/HepG2/gene/RNA_combined.csv", sep=",")
gene_expr_df.columns = [col.strip() for col in gene_expr_df.columns]
gene_expr_df = gene_expr_df[["gene_id", "gene_average"]]
gene_expr_df["gene_average"] = pd.to_numeric(gene_expr_df["gene_average"], errors="coerce")

# 合并 gene 层面的表达值，用于筛选
best_tss = best_tss.merge(gene_expr_df, on="gene_id", how="inner")

# 删除表达值为0的基因
best_tss = best_tss[best_tss["gene_average"] > 0]

# 保存结果
best_tss.to_csv("./inputs/data/RNA/HepG2/HepG2_gene_tss_by_max_expr.csv", sep=',', index=False)
print("前五行：\n", best_tss.head())
