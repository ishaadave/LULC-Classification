import os
import random
import torch
import rasterio
import matplotlib.pyplot as plt
import numpy as np

from dataset_loader import dataset_path, classes
from model import LULCCNN

# Load model
model = LULCCNN()
model.load_state_dict(torch.load("lulc_model.pth"))   # changed here
model.eval()

# Pick random class
random_class = random.choice(classes)

# Pick random image from that class
class_folder = os.path.join(dataset_path, random_class)
random_image = random.choice(os.listdir(class_folder))

img_path = os.path.join(class_folder, random_image)

# Read image
with rasterio.open(img_path) as src:
    image = src.read().astype("float32")

# Normalize same as training
image = image / 10000.0
image = np.clip(image, 0, 1)

# Convert to tensor
input_tensor = torch.tensor(
    image,
    dtype=torch.float32
).unsqueeze(0)

# Prediction
with torch.no_grad():
    output = model(input_tensor)
    probabilities = torch.softmax(output, dim=1)

    predicted_idx = torch.argmax(probabilities, dim=1).item()
    confidence = probabilities[0][predicted_idx].item() * 100

predicted_class = classes[predicted_idx]

# RGB display (bands 4,3,2)
rgb = image[[3, 2, 1], :, :]
rgb = np.transpose(rgb, (1, 2, 0))

plt.imshow(rgb)
plt.title(
    f"Actual: {random_class} | Predicted: {predicted_class}"
)
plt.axis("off")
plt.show()

print("Actual Class:", random_class)
print("Predicted Class:", predicted_class)
print(f"Confidence: {confidence:.2f}%")
