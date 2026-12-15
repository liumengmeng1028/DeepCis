import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info

class GenomeDataset(Dataset):
    """
    用于加载 HCT116 或其他细胞系的 HDF5 数据。
    zero_cols: 可指定要置零的特征列（模拟敲除实验）
    """
    def __init__(self, hdf5_path, zero_cols=None):
        self.hdf5_path = hdf5_path
        self.zero_cols = zero_cols
        self.file_handle = None

        with h5py.File(self.hdf5_path, 'r') as f:
            self.keys = list(f.keys())

    def __len__(self):
        return len(self.keys)

    def _get_file_handle(self):
        if self.file_handle is None:
            worker_info = get_worker_info()
            if worker_info is None:
                self.file_handle = h5py.File(self.hdf5_path, 'r')
            else:
                self.file_handle = h5py.File(self.hdf5_path, 'r', swmr=True)
        return self.file_handle

    def __getitem__(self, idx):
        f = self._get_file_handle()
        key = self.keys[idx]
        group = f[key]
        data_dict = {k: np.array(group[k]) for k in group.keys()}

        e_feature = np.nan_to_num(data_dict['E_feature'], nan=0.0)
        if self.zero_cols is not None:
            for col in self.zero_cols:
                e_feature[:, :, col] = 0.0

        return {
            'E_base': torch.from_numpy(data_dict['E_base']).long(),
            'E_feature': torch.from_numpy(e_feature).float(),
            'E_hic': torch.from_numpy(data_dict['E_hic']).float(),
            'E_pos': torch.from_numpy(data_dict['E_pos']).long(),
            'G_pos': torch.from_numpy(data_dict['G_pos']).long().squeeze(),
            'G_gpos': torch.from_numpy(data_dict['G_gpos']).long().unsqueeze(0),
            'tpm': torch.from_numpy(np.log1p(data_dict['tpm'])).float().squeeze(),
            'E_mask': torch.from_numpy(data_dict['E_mask']).bool(),
        }

def get_data_loader(hdf5_path, batch_size=1, zero_cols=None):
    dataset = GenomeDataset(hdf5_path, zero_cols=zero_cols)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

if __name__ == "__main__":
    HDF5_PATH = "./work/sample_new/sample_overall_32_16_0707/merged_train_log_norm.h5"
    ZERO_COLS = None  # 可模拟敲除，比如 [0,1,2] 表示将第0、1、2列置零

    data_loader = get_data_loader(HDF5_PATH, batch_size=1, zero_cols=ZERO_COLS)

    # 获取一个样本
    sample = next(iter(data_loader))

    print("=== Sample input structure ===")
    for key, value in sample.items():
        print(f"{key}: type={type(value)}, shape={value.shape}")
