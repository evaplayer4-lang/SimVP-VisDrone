from .dataloader_taxibj import load_data as load_taxibj
from .dataloader_moving_mnist import load_data as load_mmnist

# ---------- VisDrone 数据加载（直接整合在此文件）----------
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class VisDroneDataset(Dataset):
    def __init__(self, root_dir, split, pred_frames=10):
        self.split_dir = os.path.join(root_dir, split)
        if not os.path.exists(self.split_dir):
            raise FileNotFoundError(f'Directory not found: {self.split_dir}')
        file_list = [os.path.join(self.split_dir, f)
                     for f in os.listdir(self.split_dir) if f.endswith('.npy')]
        self.samples = []
        for file in file_list:
            data = np.load(file, allow_pickle=True)
            for sample in data:
                self.samples.append(sample)
        self.mean = 0.0
        self.std = 1.0
        # ... 原有代码，最后加一句
        self.pred_frames = pred_frames

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        y = y[:self.pred_frames]  # 只保留前 pred_frames 帧目标
        x = torch.from_numpy(x.astype(np.float32))
        y = torch.from_numpy(y.astype(np.float32))
        return x, y

def load_visdrone(batch_size, val_batch_size, data_root, num_workers, pred_frames=10):
    train_set = VisDroneDataset(
        root_dir=os.path.join(data_root, 'visdrone_processed'), split='train', pred_frames=pred_frames)
    val_set = VisDroneDataset(
        root_dir=os.path.join(data_root, 'visdrone_processed'), split='val', pred_frames=pred_frames)
    test_set = val_set

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        pin_memory=True, num_workers=num_workers)
    val_loader = DataLoader(
        val_set, batch_size=val_batch_size, shuffle=False,
        pin_memory=True, num_workers=num_workers)
    test_loader = DataLoader(
        test_set, batch_size=val_batch_size, shuffle=False,
        pin_memory=True, num_workers=num_workers)

    mean, std = 0.0, 1.0
    return train_loader, val_loader, test_loader, mean, std
# --------------------------------------------------------

def load_data(dataname, batch_size, val_batch_size, data_root, num_workers, **kwargs):
    if dataname == 'taxibj':
        return load_taxibj(batch_size, val_batch_size, data_root, num_workers)
    elif dataname == 'mmnist':
        return load_mmnist(batch_size, val_batch_size, data_root, num_workers)
    elif dataname == 'visdrone':
        pred_frames = kwargs.get('pred_frames', 10)
        return load_visdrone(batch_size, val_batch_size, data_root, num_workers,  pred_frames)
    else:
        raise ValueError(f'Unknown dataname: {dataname}')