# DeepCis

DeepCis predicts gene expression from DNA sequence, epigenomic signals, and 3D chromatin (Hi-C) features. It considers up to 90 candidate cis-regulatory elements (cCREs) on either side of a transcription start site (TSS) within a ±1.5 Mb window. Two cascaded Transformer encoders learn local sequence/epigenomic representations and model long-range interactions among cCREs and the target gene.

This repository accompanies *DeepCis: A Transformer-based Multi-Omics Framework for Cross-Scale Explainability in Gene Regulatory Element Identification*. It provides the model implementations, data preprocessing and analysis scripts, and a synthetic preprocessing check. Reproducing the full analyses requires external ENCODE/4DN datasets, local path configuration, and trained model checkpoints.

## Environment and quick start

### 1. Synthetic preprocessing check

From a Linux shell with Python available, run the lightweight preprocessing check in an isolated environment:

```bash
git clone --branch v1.0-manuscript [https://github.com/liumengmeng1028/DeepCis.git](https://github.com/liumengmeng1028/DeepCis.git)
cd DeepCis
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scikit-learn
python scripts/smoke_test.py
The test generates temporary inputs, verifies train-only scaling on held-out samples, and checks the output of chromosome-wise Hi-C SVD. It concludes with Synthetic preprocessing checks passed. (it does not train a model or reproduce manuscript figures).2. Full training and analysis environmentDeepCis was developed and tested on Linux with Python 3.11, PyTorch 2.3.1 (CUDA 12.1), torchvision 0.18.1, torchaudio 2.3.1, pandas, and bedtools. We recommend creating the Conda environment first and then installing the remaining Python dependencies:Bashconda create -n deepcis python=3.11 -y
conda activate deepcis
conda install pytorch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 pytorch-cuda=12.1 -c pytorch -c nvidia
conda install -c bioconda bedtools
python -m pip install -r requirements.txt
(Adjust the pytorch-cuda version to match your local GPU driver, or install CPU-only PyTorch if running without a GPU.)Certain downstream genomic and visualization scripts additionally require HiCExplorer, hic2cool, Juicer Tools (with Java), liftOver, FIMO, HOMER, or pyGenomeTracks. Install the tools required for the specific analyses you plan to run.Prepare inputsSee data sources, accessions, and HDF5 layout for dataset details. All paths are relative to the repository root: inputs/ holds source and intermediate files, work/ holds derived data, logs, and checkpoints, resources/ holds auxiliary datasets and tools, and tracks/ holds visualization files. Run analysis scripts from a dedicated working directory and configure input, output, log, and checkpoint paths before execution.Generate a local split configuration file before running the preprocessing commands below (existing split.local.json files are left untouched):Bashpython scripts/make_split.py
# Review split.local.json and prepare the input files first.
python dataprocessing/c3_log_norm_1.py --phase train_validation
python dataprocessing/c3_log_norm_1.py --phase final_test
python dataprocessing/d4_hic_norm.py --input-root inputs/matrices --output-root work/hic --reduce-dims 32,64
The first scaling pass fits normalization ranges on training data only; the second applies the saved scaler to the configured test chromosomes, including HCT116. For genome-wide HCT116 evaluation, supply the full autosome list using the same fitted scaler. Hi-C SVD defaults to the training cell lines and chromosomes; use --cell-lines and --chromosomes with comma-separated lists for other inputs. Check work/results/svd_provenance.csv to verify file coverage and output dimensions.Model and analysis guideTaskStarting pointsInput preparation and sample packingdataprocessingSpatial addition after local encoding32-component model and trainingConcatenation and no-spatial controlsSpatial concatenation and sequence + epigenomeOther architectures and ablationsadd_model, concat_model and gate_fusion_modelExpression evaluation and feature selectionEvaluation and subset searchK562 enhancer evaluationAttention export, matching and AUCGenomic intervals, TADs, TFs and hub elementsanalyse and local_analyzeIn silico cCRE maskingMasking analysisFor the 32-component example, configure train_paths, val_paths, PRETRAINED_WEIGHTS, and train_config in the training module. Use a compatible initialization checkpoint for pretrained runs, or set PRETRAINED_WEIGHTS = None to train from scratch. In evaluation scripts, set WEIGHTS to the target checkpoint and verify cell_line_test_dirs before launching:Bashpython -m concat_model.train_model_concat_32_global_add_hic
python -m concat_model.concat_test_1
Notes on manuscript splits and evaluationThe manuscript uses GM12878, HepG2, K562, and HeLaS3 for model development, reserving chr16 for validation, chr6 for testing, and HCT116 for unseen cell-line evaluation.Splits. dataprocessing/g2.py illustrates the manuscript split for 64-component inputs (g3.py includes H1 and holds out chr18 alongside chr6). For a 32-component run under the manuscript split, point the merge paths to the 32-component inputs and output directory. g_combine_h5.py pools K562 chromosomes for scoring.Feature selection. Exhaustive epigenomic subset search (2–6 features) is performed strictly on the validation chromosome (chr16) to prevent test-set leakage.Regulatory Contribution Score (RCS). Raw RCS ($\text{RCS}_{\text{raw}}$) is defined as the head-averaged pre-softmax gene-to-cCRE attention logit (exported as attn_score), followed by a within-gene softmax over valid cCREs ($\text{RCS}_{\text{norm}}$). The K562 AUC script computes within-gene softmax directly from attn_score over matched enhancer–gene pairs.In silico masking. The masking script masks at least one valid cCRE per gene when a knockout dictionary is supplied. For an unmasked baseline, evaluate the same samples without passing a knockout dictionary.Attribution and licensePortions of the Transformer implementation derive from CREaTor. Original copyright notices are retained. See the GNU General Public License and individual source headers for details. When reporting results, please record the Git commit, input accessions, data split, checkpoint, and software environment.
