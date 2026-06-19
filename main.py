#CHEKING THE CLASSES IN THE DATASET
# import os

# dataset_path = dataset_path = r"C:\Users\user\Desktop\ds\images\remote_sensing\otherDatasets\sentinel_2\tif"

# classes = os.listdir(dataset_path)

# print(classes)

# CHECKING THE IMG SHAPE AND BANDS
# import os
# import rasterio

# dataset_path = r"C:\Users\user\Desktop\ds\images\remote_sensing\otherDatasets\sentinel_2\tif"

# # pick first class
# first_class = os.listdir(dataset_path)[0]

# # pick first image inside that class
# first_image = os.listdir(os.path.join(dataset_path, first_class))[0]

# # full image path
# img_path = os.path.join(dataset_path, first_class, first_image)

# print("Class:", first_class)
# print("Image:", first_image)

# # read tif
# with rasterio.open(img_path) as src:
#     img = src.read()

# print("Shape:", img.shape)
# print("Bands:", src.count)


import os
import rasterio
import matplotlib.pyplot as plt
import numpy as np

dataset_path = r"C:\Users\user\Desktop\ds\images\remote_sensing\otherDatasets\sentinel_2\tif"

first_class = "River"

# USING WE CAN CHECK DIFF DIFF IMAGES CURRENTLY WE CAN SEE OF RIVER WE CAN CHANGE IT TO OTHER CLASSES EG WE CAN WRITE FOR "Forest" OR "Urban" ETC
first_image = os.listdir(os.path.join(dataset_path, first_class))[0]

img_path = os.path.join(dataset_path, first_class, first_image)

with rasterio.open(img_path) as src:
    img = src.read()

print("Shape:", img.shape)

# Use bands 4,3,2 for RGB-like visualization
rgb = img[[3,2,1], :, :]

# Convert (channels,height,width) → (height,width,channels)
rgb = np.transpose(rgb, (1,2,0))

# Normalize for display
rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min())

plt.imshow(rgb)
plt.title(first_class)
plt.show()
