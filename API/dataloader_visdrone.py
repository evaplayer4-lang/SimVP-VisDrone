
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class VisDroneDataset(Dataset):
    def __init__(self, root_dir, split):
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

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        x = torch.from_numpy(x.astype(np.float32))
        y = torch.from_numpy(y.astype(np.float32))
        return x, y


def load_data(batch_size, val_batch_size, data_root, num_workers, **kwargs):
    train_set = VisDroneDataset(root_dir=os.path.join(data_root, 'visdrone_processed'), split='train')
    val_set = VisDroneDataset(root_dir=os.path.join(data_root, 'visdrone_processed'), split='val')
    test_set = val_set
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=val_batch_size, shuffle=False, pin_memory=True, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=val_batch_size, shuffle=False, pin_memory=True, num_workers=num_workers)
    mean, std = 0.0, 1.0
    return train_loader, val_loader, test_loader, mean, std
