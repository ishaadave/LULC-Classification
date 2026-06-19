import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import DataLoader, Subset
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

from dataset_loader import EuroSATDataset, dataset_path, classes
from model import LULCCNN


# ----------------------------
# DEVICE
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ----------------------------
# LOAD DATASET
# ----------------------------
print("\nLoading dataset...")

dataset = EuroSATDataset(dataset_path)

test_indices = torch.load("test_indices.pth")
test_dataset = Subset(dataset, test_indices)

print(f"Test samples: {len(test_dataset)}")


test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)


# ----------------------------
# LOAD MODEL
# ----------------------------
print("\nLoading model...")

model = LULCCNN(num_classes=len(classes)).to(device)
model.load_state_dict(torch.load("lulc_model.pth", map_location=device))
model.eval()


# ----------------------------
# EVALUATION LOOP
# ----------------------------
all_labels = []
all_predictions = []

correct = 0
total = 0

print("\nStarting evaluation...\n")

with torch.no_grad():
    for batch_idx, (images, labels) in enumerate(test_loader):

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predicted.cpu().numpy())

        if batch_idx % 50 == 0:
            print(f"Processed batch {batch_idx}/{len(test_loader)}")


# ----------------------------
# ACCURACY
# ----------------------------
accuracy = accuracy_score(all_labels, all_predictions)

print("\n========================")
print("EVALUATION COMPLETE")
print("========================")
print(f"Total samples: {total}")
print(f"Correct predictions: {correct}")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("========================\n")


# ----------------------------
# CLASSIFICATION REPORT
# ----------------------------
print("Classification Report:\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=classes,
        zero_division=0
    )
)


# ----------------------------
# CONFUSION MATRIX
# ----------------------------
cm = confusion_matrix(all_labels, all_predictions)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - EuroSAT CNN")
plt.tight_layout()
plt.show()


# ----------------------------
# CLASS-WISE ACCURACY
# ----------------------------
cm_np = np.array(cm)
class_accuracy = cm_np.diagonal() / cm_np.sum(axis=1)

print("\nClass-wise Accuracy:\n")

for i, acc in enumerate(class_accuracy):
    print(f"{classes[i]}: {acc * 100:.2f}%")
