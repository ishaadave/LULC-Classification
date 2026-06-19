import torch
import rasterio
import matplotlib.pyplot as plt
import numpy as np

from model import LULCCNN
from dataset_loader import classes

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load model
model = LULCCNN().to(device)
model.load_state_dict(
    torch.load("lulc_model.pth", map_location=device)
)
model.eval()

# Image path
img_path = r"C:\Users\user\Desktop\ds\images\remote_sensing\otherDatasets\sentinel_2\tif\Forest\Forest_1.tif"

# Read image
with rasterio.open(img_path) as src:
    image = src.read().astype("float32")

# Normalize (same as training)
image = image / 10000.0
image = np.clip(image, 0, 1)

# Convert to tensor
image_tensor = torch.tensor(
    image,
    dtype=torch.float32
).unsqueeze(0).to(device)

# Prediction
with torch.no_grad():
    output = model(image_tensor)

    probabilities = torch.softmax(output, dim=1)
    confidence, predicted = torch.max(probabilities, 1)

predicted_class = classes[predicted.item()]

print("Predicted Class:", predicted_class)
print(f"Confidence: {confidence.item() * 100:.2f}%")

# RGB display (bands 4,3,2)
rgb = image[[3, 2, 1], :, :]
rgb = np.transpose(rgb, (1, 2, 0))

plt.imshow(rgb)
plt.title(f"Prediction: {predicted_class}")
plt.axis("off")
plt.show()
