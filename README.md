# DeepCis

DeepCis predicts gene expression from DNA sequence, epigenomic signals, and 3D chromatin (Hi-C) features. It considers up to 90 candidate cis-regulatory elements (cCREs) on either side of a transcription start site (TSS) within a ±1.5 Mb window. Two cascaded Transformer encoders learn local sequence/epigenomic representations and model long-range interactions among cCREs and the target gene.

This repository accompanies *DeepCis: A Transformer-based Multi-Omics Framework for Cross-Scale Explainability in Gene Regulatory Element Identification* and provides the source code for data preprocessing, model training, evaluation, and downstream interpretability analyses.

## Scripts overview

| Task | Scripts / Directories |
|---|---|
| Data preprocessing and HDF5 packing | [dataprocessing](dataprocessing/) (`c3_log_norm_1.py`, `d4_hic_norm.py`, `g2.py`, `g_combine_h5.py`) |
| Main 32-component spatial-addition model | [Model](concat_model/model_concat_32_global_add_hic.py) and [training](concat_model/train_model_concat_32_global_add_hic.py) |
| Alternative fusion and no-Hi-C controls | [Spatial concatenation](concat_model/model_concat_32_hic.py), [sequence + epigenome](concat_model/model_concat_no_hic.py), [add_model](add_model/), [gate_fusion_model](gate_fusion_model/) |
| Expression evaluation and feature selection | [Evaluation](concat_model/concat_test_1.py), [ablation](concat_model/concat_test_ablation.py), and [exhaustive subset search](concat_model/concat_test_exhaustive_selection.py) |
| K562 enhancer scoring and AUC | [Attention export](CREattn/get_calcuate_attn_K562_norm.py), [cCRE matching](CREattn/get_cre_match.py), and [AUC calculation](CREattn/get_calculate_auc.py) |
| In silico cCRE masking | [Masking analysis](CREattn/knock_out_test.py) |
| TADs, TFs, motifs, and hub cCRE analyses | [analyse](analyse/) and [local_analyze](local_analyze/) |

Before running any script, configure the local input, output, and checkpoint paths inside the target module.

## Notes on manuscript analyses

- **Data split:** `GM12878`, `HepG2`, `K562`, and `HeLaS3` are used for model development, with `chr16` reserved for validation, `chr6` for held-out testing, and `HCT116` for unseen cell-line evaluation.
- **Feature selection:** `concat_model/concat_test_exhaustive_selection.py` performs exhaustive epigenomic subset search (`2–6` features) on the validation chromosome (`chr16`).
- **Regulatory Contribution Score (RCS):** `CREattn/get_calcuate_attn_K562_norm.py` computes raw RCS (`attn_score`) as the head-averaged pre-softmax gene-to-cCRE attention logit and normalized RCS (`normalized_attn_score`) via a within-gene softmax over all valid cCREs. `CREattn/get_calculate_auc.py` evaluates K562 enhancer prioritization directly using `normalized_attn_score`.
- **In silico masking:** `CREattn/knock_out_test.py` evaluates top- and bottom-ranked cCRE masking across the five manuscript cell lines, using `knockout_dict=None` for the 0% unmasked baseline.

## Data and dependencies

- **Data:** See [data/README.md](data/README.md) for ENCODE/4DN accessions and HDF5 input layouts.
- **Dependencies:** Reference Python dependencies are listed in `environment.yml` and `requirements.txt` (primarily PyTorch, NumPy, pandas, scikit-learn, and h5py).

## Attribution and license

Portions of the Transformer implementation derive from [CREaTor](https://github.com/DLS5-Omics/CREaTor). Original copyright notices are retained. This repository is released under the [GNU General Public License](LICENSE).
