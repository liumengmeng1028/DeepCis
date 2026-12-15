# Input data

The accessions below follow Supplementary Table 1. Search [ENCODE](https://www.encodeproject.org/) for `ENCFF` files and [4D Nucleome](https://data.4dnucleome.org/) for `4DNFI` files. Candidate cis-regulatory elements come from [SCREEN](https://screen.encodeproject.org/). A dash means no accession was listed. Keep the assay order consistent across cell lines and document the handling of missing signals.

| Assay | GM12878 | HepG2 | K562 | HeLaS3 | HCT116 |
|---|---|---|---|---|---|
| CTCF | ENCFF644EEX | ENCFF841SRT | ENCFF682MFJ | ENCFF179RSE | ENCFF388PVO |
| DNase | ENCFF960FMM<br>ENCFF428XFI | ENCFF113VII<br>ENCFF546MZK | ENCFF414OGC<br>ENCFF338LXW | ENCFF757GHL<br>ENCFF660ZUF<br>ENCFF194NJI<br>ENCFF949GHX | ENCFF906MKW<br>ENCFF431JDU |
| EP300 | ENCFF545BXW | ENCFF705FOY | ENCFF198BYC | ENCFF541JEL | - |
| H2AFZ | ENCFF935EGN | ENCFF253PND | ENCFF621DJP | ENCFF441QMQ | ENCFF863EHT |
| H3K27ac | ENCFF469WVA | ENCFF022TZG | ENCFF381NDD | ENCFF658XKZ | ENCFF169MCH |
| H3K27me3 | ENCFF919DOR | ENCFF437XHN | ENCFF139KZL | ENCFF094TNZ | ENCFF717ZKL |
| H3K36me3 | ENCFF380LZI | ENCFF247LOP | ENCFF347YYH | ENCFF157RUQ | ENCFF540FPB |
| H3K4me1 | ENCFF564KBE | ENCFF576YVM | ENCFF607SUJ | ENCFF860GGZ | ENCFF337BPL |
| H3K4me2 | ENCFF627OKN | ENCFF057BKO | ENCFF959YJV | ENCFF648MSR | ENCFF693HVA |
| H3K4me3 | ENCFF287HAO | ENCFF500VAH | ENCFF911JVK | ENCFF460QIU | ENCFF649ZLF |
| H3K79me2 | ENCFF931USZ | ENCFF655XBP | ENCFF544AVW | ENCFF523XAV | ENCFF631DLM |
| H3K9ac | ENCFF599TRR | ENCFF040RHK | ENCFF286WRJ | ENCFF601MHG | ENCFF743PJP |
| H3K9me3 | ENCFF683HCZ | ENCFF754ROM | ENCFF601JGK | ENCFF658AOG | ENCFF254TIW |
| H4K20me1 | ENCFF479XIQ | ENCFF330AIV | ENCFF605FAF | ENCFF116YMZ | ENCFF349NQI |
| POLR2A | ENCFF200WHZ | ENCFF761IJZ | ENCFF806LCJ | ENCFF193YCT | ENCFF802CGI |
| POLR2AphosphoS5 | ENCFF559YIO | ENCFF801BXZ | ENCFF907FLD | ENCFF738UXP | ENCFF855XPI |
| Hi-C | ENCFF256UOW | ENCFF306VTV | ENCFF616PUW | 4DNFIBY3UHJB | 4DNFIXB4O92R |
| polyA plus RNA-seq | ENCFF783CHM<br>ENCFF485OUK<br>ENCFF673WNZ<br>ENCFF741PAY | ENCFF977QAI<br>ENCFF642NRP<br>ENCFF416RHJ<br>ENCFF938LTW | ENCFF741NSE<br>ENCFF752DDP<br>ENCFF337XTV<br>ENCFF173RJM | ENCFF798WQM<br>ENCFF975NGG<br>ENCFF364YCB<br>ENCFF008ARC | ENCFF654QMA<br>ENCFF003PGO<br>ENCFF651GQO<br>ENCFF964VPA |

## File layout

Run commands from the repository root. The sample paths refer to local working directories. Keep each input aligned to the same genome assembly and coordinate convention.

- `inputs/output/<cell>/merged/merged_<chr>_signals.csv` contains `chrom`, `start`, `end`, `position` and 16 signal columns. The scaler ignores `range_key` and `ATAC_signal`.
- `inputs/matrices/<cell>/<chr>_cCRE_matrix.npz` contains the cCRE contact array `new_matrix`. Preserve the corresponding `chrom_info` row order from `d3_map_cool_cre.py`.
- SVD output `<chr>_cCRE_matrix_32d.csv` or `<chr>_cCRE_matrix_64d.csv` contains numeric components only. Before sample packing, prepend the original `chrom`, `start`, `end` columns in the same order and save as `<chr>_cCRE_matrix.csv` in a dimension-specific directory. Check row counts and update `hic_dir` and `feature_dir` in the packer.
- For example, `dataprocessing/f2_sample_packing_overall_9.py` illustrates HCT116 packing for 32 components. Set `params`, the TPM file and the log path first. Create all parent directories used by log handlers. The numbered packers represent alternatives for different inputs.

## Example HDF5 schema

Each gene has its own group. The 32-component spatial addition model expects these datasets before batching.

| Dataset | Shape | Meaning |
|---|---|---|
| `E_base` | 180 × 350 | Encoded bases |
| `E_feature` | 180 × 350 × 16 | Base-level epigenomic signals |
| `E_hic` | 180 × 32 | Spatial features |
| `E_pos`, `E_mask` | 180 each | Element positions and valid tokens |
| `G_pos`, `G_gpos` | 1 and 2000 | TSS and gene-window coordinates |
| `tpm` | 1 | Expression before the training loader applies `log1p` |

Additional analyses use K562 enhancer labels and gene IDs, FANTOM5 annotations, dbSUPER, TF peaks and signal tracks, and TF–target annotations. The manuscript describes the data sources. This repository contains no sequencing files or model weights.
