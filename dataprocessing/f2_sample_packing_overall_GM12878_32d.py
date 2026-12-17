import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import multiprocessing as mp
import logging
import h5py

os.makedirs("./work/logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("./work/logs/f2_processing.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 全局参数配置
MAX_REG_ELEMENTS = 180
NUM_FEATURES = 16
CHROMOSOMES = [f"chr{i}" for i in list(range(1, 23)) + ["X"]]
NON_FEATURE_COLS = ["chrom", "start", "end", "position", "range_key"]
MAX_SEQ_LENGTH = 350


def save_to_h5(output_path, chrom_data):
    with h5py.File(output_path, 'w') as f:
        for gene_id, data in chrom_data.items():
            gene_group = f.create_group(gene_id)
            for key, value in data.items():
                gene_group.create_dataset(key, data=np.array(value), compression="gzip")
    logger.info(f"Successfully saved {output_path}")


def load_global_tpm():
    tpm_path = "./inputs/data/RNA/GM12878/GM12878_gene_tss_by_max_expr.csv"
    return pd.read_csv(tpm_path, sep=',', usecols=["gene_id", "gene_average"])


def load_chrom_tpm(chrom, tpm_df, gene_dir):
    gene_file = os.path.join(gene_dir, f"{chrom}_up_down_cCRE.csv")
    reg_df = pd.read_csv(gene_file, sep=',')
    return pd.merge(reg_df, tpm_df, on="gene_id", how="inner")


def generate_gpos(tss, flank=1000):
    return np.arange(tss - flank, tss + flank, dtype=np.int32)


def process_gene(group, feature_df, base_df, hic_df):
    data = {
        'E_base': np.zeros((MAX_REG_ELEMENTS, MAX_SEQ_LENGTH), dtype=np.int8),
        'E_feature': np.full((MAX_REG_ELEMENTS, MAX_SEQ_LENGTH, NUM_FEATURES), 0, dtype=np.float32),
        'E_hic': np.zeros((MAX_REG_ELEMENTS, 32), dtype=np.float32),
        'E_pos': np.zeros(MAX_REG_ELEMENTS, dtype=np.int32),
        'E_mask': np.zeros(MAX_REG_ELEMENTS, dtype=bool),
        'G_pos': np.array([group['tss'].iloc[0]], dtype=np.int32),
        'G_gpos': generate_gpos(group['tss'].iloc[0]),
        'tpm': np.array([group['gene_average'].iloc[0]], dtype=np.float32)
    }

    feature_index = feature_df.groupby("range_key").indices
    base_index = base_df.groupby("range_key").indices
    hic_pos_dict = dict(zip(hic_df['range_key'], hic_df.index))

    for reg_idx, (_, reg) in enumerate(group.iterrows()):
        chrom, start, end = reg['chrom'], reg['start'], reg['end']
        reg_length = abs(end - start)
        range_key = f"{chrom}_{start}_{end}"

        if range_key not in feature_index or range_key not in base_index:
            logger.info("range_index not exist")
            continue

        feature_subset = feature_df.iloc[feature_index[range_key]]
        base_subset = base_df.iloc[base_index[range_key]]

        if len(feature_subset) != reg_length or len(base_subset) != reg_length:
            logger.info("length mismatch")
            continue

        valid_length = min(reg_length, MAX_SEQ_LENGTH)
        feature_data = feature_subset.drop(NON_FEATURE_COLS, axis=1).values
        base_data = base_subset.drop(NON_FEATURE_COLS, axis=1).values.squeeze()

        assert feature_data.shape[0] == valid_length, f"feature_data length mismatch: {feature_data.shape[0]} != {valid_length}"
        assert base_data.shape[0] == valid_length, f"base_data length mismatch: {base_data.shape[0]} != {valid_length}"

        data['E_base'][reg_idx, :valid_length] = base_data
        data['E_feature'][reg_idx, :valid_length] = feature_data
        data['E_pos'][reg_idx] = start
        data['E_mask'][reg_idx] = True

        if range_key in hic_pos_dict:
            row_idx = hic_pos_dict[range_key]
            data['E_hic'][reg_idx] = hic_df.iloc[row_idx, 3:-1].values

    return data


def process_chromosome(chrom, params):
    logger.info(f"Start Processing {chrom}...")
    tpm_df = load_global_tpm()
    chrom_df = load_chrom_tpm(chrom, tpm_df, params['gene_dir'])

    try:
        feature_path = os.path.join(params['feature_dir'], f"{chrom}_chip_features_normalized.csv")
        feature_df = pd.read_csv(feature_path, sep=',')
        feature_df["range_key"] = feature_df.apply(lambda r: f"{r['chrom']}_{r['start']}_{r['end']}", axis=1)
    except Exception as e:
        logger.info(f"Load {chrom} feature data failed: {e}")
        return

    try:
        base_path = os.path.join(params['base_dir'], f"GM12878_{chrom}_DNA_base.csv")
        base_df = pd.read_csv(base_path, sep=',')
        base_df['range_key'] = base_df.apply(lambda r: f"{r['chrom']}_{r['start']}_{r['end']}", axis=1)
    except Exception as e:
        logger.info(f"Load {chrom} base data failed: {e}")
        return

    try:
        hic_path = os.path.join(params['hic_dir'], f"{chrom}_cCRE_matrix.csv")
        hic_df = pd.read_csv(hic_path, sep=',')
        hic_df['range_key'] = hic_df.apply(lambda r: f"{r['chrom']}_{r['start']}_{r['end']}", axis=1)
    except Exception as e:
        logger.info(f"Load {chrom} hic data failed: {e}")
        return

    chrom_data = {}
    for gene_id, group in tqdm(chrom_df.groupby('gene_id'), desc=f"Processing {chrom}"):
        try:
            chrom_data[gene_id] = process_gene(group, feature_df, base_df, hic_df)
        except Exception as e:
            logger.error(f"Process {gene_id} failed: {e}")
            continue

    output_path = os.path.join(params['output_dir'], f"{chrom}_log_norm.h5")
    save_to_h5(output_path, chrom_data)
    logger.info(f"Successfully saved {chrom}: {output_path} ({len(chrom_data)} samples)")


def main():
    params = {
        'gene_dir': "./inputs/output/GM12878/up_down_CRE/all_0703",
        'feature_dir': "./work/preprocessing/normalized/GM12878",
        'base_dir': "./inputs/output/GM12878/encoded_DNA_base",
        'hic_dir': "./inputs/output/GM12878/CRE_reduce/CRE_matrix_32d/SVD/",
        'output_dir': "./work/output/GM12878/sample/sample_overall_32_16_0703/",
    }
    os.makedirs(params['output_dir'], exist_ok=True)
    with mp.Pool(12) as pool:
        pool.starmap(process_chromosome, [(chrom, params) for chrom in CHROMOSOMES])


if __name__ == "__main__":
    main()