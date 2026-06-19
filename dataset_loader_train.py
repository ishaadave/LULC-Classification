import os
from torch.utils.data import DataLoader
from dataset_loader import EuroSATDataset, dataset_path

# Create dataset
dataset = EuroSATDataset(dataset_path)

# Create DataLoader
train_loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

# Check one batch
for images, labels in train_loader:
    print("Batch image shape:", images.shape)
    print("Batch label shape:", labels.shape)
    break
