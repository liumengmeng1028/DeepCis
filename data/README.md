# Input data

The accessions below follow Supplementary Table 1. Search [ENCODE](https://www.encodeproject.org/) for `ENCFF` files and [4D Nucleome](https://data.4dnucleome.org/) for `4DNFI` files. Candidate cis-regulatory elements (cCREs) are obtained from [SCREEN](https://screen.encodeproject.org/). All models expect a fixed 16-channel epigenomic input tensor per cCRE in consistent assay order; because `EP300` ChIP-seq data are unavailable for `HCT116` (`-`), the `EP300` channel is zero-padded during sample construction to preserve input dimensionality.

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

## Intermediate file layout

All inputs should be aligned to the same genome assembly (`GRCh38`) and coordinate convention:

- `inputs/output/<cell>/merged/merged_<chr>_signals.csv`: contains `chrom`, `start`, `end`, `position`, and the 16 epigenomic signal columns (excluding `range_key` and `ATAC_signal` during scaling).
- `inputs/matrices/<cell>/<chr>_cCRE_matrix.npz`: contains the cCRE Hi-C contact array `new_matrix`, preserving the `chrom_info` row order from `dataprocessing/d3_map_cool_cre.py`.
- `<chr>_cCRE_matrix_32d.csv` / `<chr>_cCRE_matrix_64d.csv`: truncated SVD outputs containing numeric components; prepend the matching `chrom`, `start`, `end` columns and save as `<chr>_cCRE_matrix.csv` prior to sample packing (see `dataprocessing/f2_sample_packing_overall_9.py` for an example).

## HDF5 input schema

Each gene is stored as a separate HDF5 group. The 32-component spatial-addition model expects the following datasets per gene before batching:

| Dataset | Shape | Description |
|---|---|---|
| `E_base` | 180 × 350 | Encoded DNA sequence bases |
| `E_feature` | 180 × 350 × 16 | Base-level epigenomic signals |
| `E_hic` | 180 × 32 | Truncated SVD 3D spatial features |
| `E_pos`, `E_mask` | 180 each | cCRE genomic positions and valid-token mask |
| `G_pos`, `G_gpos` | 1 and 2000 | Target gene TSS and gene-window coordinates |
| `tpm` | 1 | Raw TPM expression (transformed via `log1p` in the loader) |

Downstream analyses additionally use K562 CRISPR enhancer benchmarks, FANTOM5 annotations, dbSUPER super-enhancers, ENCODE TF ChIP-seq tracks, and hTFtarget/TRRUST TF–target annotations as described in the manuscript.
