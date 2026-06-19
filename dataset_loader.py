import os
import torch
import rasterio
from torch.utils.data import Dataset

# Dataset path
dataset_path = r"C:\Users\user\Desktop\ds\images\remote_sensing\otherDatasets\sentinel_2\tif"

# Sort classes for consistent ordering
classes = sorted(os.listdir(dataset_path))

# Class mapping
class_to_idx = {
    cls: idx for idx, cls in enumerate(classes)
}


class EuroSATDataset(Dataset):
    def __init__(self, dataset_path):
        self.image_paths = []
        self.labels = []

        for cls in classes:
            class_folder = os.path.join(dataset_path, cls)

            for img_name in os.listdir(class_folder):
                img_path = os.path.join(class_folder, img_name)

                self.image_paths.append(img_path)
                self.labels.append(class_to_idx[cls])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]

        # Read TIFF image
        with rasterio.open(img_path) as src:
            image = src.read().astype("float32")

        # Normalize using Sentinel-2 scaling
        image = image / 10000.0

        # Clamp values between 0 and 1
        image = torch.clamp(
            torch.tensor(image, dtype=torch.float32),
            0,
            1
        )

        # Label
        label = torch.tensor(
            self.labels[idx],
            dtype=torch.long
        )

        return image, label
