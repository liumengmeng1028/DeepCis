# DeepCis

DeepCis predicts gene expression from DNA sequence, epigenomic signals and Hi-C features. It considers up to 90 candidate cis-regulatory elements (cCREs) on either side of a transcription start site within a window of ±1.5 Mb. Two Transformer encoders learn local representations and model interactions among the elements and the target gene.

This source snapshot accompanies *DeepCis: A Transformer-based Multi-Omics Framework for Cross-Scale Explainability in Gene Regulatory Element Identification*. It includes research scripts and a synthetic preprocessing check. Reproducing the analyses requires external data, local path settings and compatible trained weights.

## Quick start

From a Linux shell with Python available, run the preprocessing check in an isolated environment.

```bash
git clone --branch v1.0-manuscript https://github.com/liumengmeng1028/DeepCis.git
cd DeepCis
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scikit-learn
python scripts/smoke_test.py
```

The test generates temporary inputs, checks train-only scaling on held-out samples and checks the output of chromosome-wise Hi-C SVD. It ends with `Synthetic preprocessing checks passed.` It does not train a model or reproduce a figure.

For training and genomic analyses, install PyTorch appropriate for the compute environment and the dependencies in [requirements.txt](requirements.txt). The list is based on imports. The original Conda environment and exact package versions have not been verified.

```bash
python -m pip install -r requirements.txt
```

Some analyses also require BEDTools, HiCExplorer, hic2cool, Juicer Tools with Java, liftOver, FIMO, HOMER or pyGenomeTracks. Install the tools used by the selected scripts.

## Prepare inputs

See [data sources, accessions and HDF5 layout](data/README.md). Paths are relative to the checkout root. `inputs/` holds source and intermediate files, `work/` holds derived data, logs and weights, `resources/` holds additional datasets and tools, and `tracks/` holds visualization files. Adapt the input, output, log and checkpoint paths in each script before use. Some research scripts execute immediately on import and can overwrite outputs. Use a dedicated working directory.

Generate a local parameter file for the two preprocessing commands below. The generator leaves an existing `split.local.json` untouched. Other scripts have their own settings.

```bash
python scripts/make_split.py
# Review split.local.json and prepare the input files first.
python dataprocessing/c3_log_norm_1.py --phase train_validation
python dataprocessing/c3_log_norm_1.py --phase final_test
python dataprocessing/d4_hic_norm.py --input-root inputs/matrices --output-root work/hic --reduce-dims 32,64
```

The first scaling pass estimates ranges from training data. The second uses the saved scaler on the configured test chromosomes, including HCT116. For genome-wide HCT116 evaluation, supply the full autosome list for that transformation with the same fitted scaler. SVD defaults to training cells and chromosomes. Use `--cell-lines` and `--chromosomes` with comma-separated lists for other inputs. Check `work/results/svd_provenance.csv` for missing files and actual dimensions.

## Model and analysis guide

| Task | Starting points |
|---|---|
| Input preparation and sample packing | [dataprocessing](dataprocessing/) |
| Spatial addition after local encoding | [32-component model](concat_model/model_concat_32_global_add_hic.py) and [training](concat_model/train_model_concat_32_global_add_hic.py) |
| Concatenation and no-spatial controls | [Spatial concatenation](concat_model/model_concat_32_hic.py) and [sequence + epigenome](concat_model/model_concat_no_hic.py) |
| Other architectures and ablations | [add_model](add_model/), [concat_model](concat_model/) and [gate_fusion_model](gate_fusion_model/) |
| Expression evaluation and feature selection | [Evaluation](concat_model/concat_test_1.py) and [subset search](concat_model/concat_test_exhaustive_selection.py) |
| K562 enhancer evaluation | [Attention export](CREattn/get_calcuate_attn_K562_norm.py), [matching](CREattn/get_cre_match.py) and [AUC](CREattn/get_calculate_auc.py) |
| Genomic intervals, TADs, TFs and hub elements | [analyse](analyse/) and [local_analyze](local_analyze/) |
| In silico cCRE masking | [Masking analysis](CREattn/knock_out_test.py) |

For the 32-component example, set `train_paths`, `val_paths`, `PRETRAINED_WEIGHTS` and `train_config` in the training module. Use a compatible initialization checkpoint for pretrained runs. Set `PRETRAINED_WEIGHTS = None` for a separate run from scratch. Set `WEIGHTS` in evaluation scripts to the actual saved model and review `cell_line_test_dirs` before launching evaluation.

```bash
python -m concat_model.train_model_concat_32_global_add_hic
python -m concat_model.concat_test_1
```

## Interpreting the research scripts

The manuscript design uses GM12878, HepG2, K562 and HeLaS3, reserving chr16 for validation, chr6 for testing and HCT116 for evaluation in an unseen cell line. Several scripts retain settings from separate experiments. The following distinctions matter when comparing outputs.

- **Splits.** `dataprocessing/g2.py` illustrates the stated split for 64 components. `g3.py` includes H1 and holds out chr18 as well as chr6. For a 32-component run with the manuscript split, adapt the 64-component merge paths to the 32-component inputs and output directory. `g_combine_h5.py` pools K562 chromosomes for scoring.
- **Feature selection.** The exhaustive search script currently targets chr6 with cell-specific subset ranges. The manuscript specifies chr16 and 2–6 features. Keep test data separate from model and feature selection.
- **Scoring.** The manuscript defines the raw regulatory contribution score (RCS) as the average of the final gene-to-cCRE logits across heads, then applies a within-gene softmax over valid cCREs. The K562 export retains the mean logit in `attn_score`. Its `normalized_attn_score` averages per-head probabilities, and `rcs_zscore` standardizes those averages. The AUC script recomputes softmax from `attn_score` over matched rows. Candidate sets and normalization order affect comparisons.
- **Masking.** The masking script selects at least one valid element even at zero percent. For an unmasked control, evaluate the same samples without a knockout dictionary. The original control results have not been independently verified.

## Attribution and license

Portions of the Transformer implementation derive from [CREaTor](https://github.com/DLS5-Omics/CREaTor). Original copyright notices are retained. See the [GNU General Public License](LICENSE) and individual source headers. When reporting results, record the Git commit, input accessions, data split, checkpoint and software environment.
