# 🌍 Land Use / Land Cover Classification using Deep Learning

This project is a deep learning-based **Land Use / Land Cover (LULC) Classification System** built using **PyTorch** and **Streamlit**.

It classifies Sentinel-2 multispectral satellite images into different land cover categories using a custom Convolutional Neural Network (CNN).

Developed collaboratively by:

- **Isha Dave**
- **Shubh Vachhani**

---

# 📌 Project Objective

The goal of this project is to classify satellite imagery into meaningful land cover classes for:

- Agriculture monitoring
- Urban planning
- Environmental analysis
- Water resource management
- Remote sensing applications

This system uses the **EuroSAT dataset** containing Sentinel-2 imagery with 13 spectral bands.

---

# 🚀 Features

## 1. Deep Learning Model
- Custom CNN architecture
- Built using PyTorch
- Trained on 13-band multispectral data

---

## 2. Streamlit Dashboard
Interactive web application for:

- Uploading `.tif` images
- Predicting land cover classes
- Confidence score display
- Top 3 predictions
- Probability visualization

---

## 3. Spectral Analysis
Includes:

- RGB composite visualization
- Individual spectral band viewer
- NDVI visualization

---

# 🗂 Project Structure

```bash
DS/
│── app.py                     # Streamlit dashboard
│── train.py                   # Model training script
│── evaluate.py                # Model evaluation
│── predict.py                 # Prediction script
│── random_test.py             # Random sample testing
│── test.py                    # Testing utilities
│── main.py                    # Main execution file
│── model.py                   # CNN model architecture
│── dataset_loader.py          # Dataset loading for testing
│── dataset_loader_train.py    # Dataset loading for training
│── lulc_model.pth             # Trained model weights
│── train_indices.pth          # Training split indices
│── test_indices.pth           # Testing split indices
│── images/                    # Sample images / outputs
```

---

# 📊 Dataset

## Dataset Download

Download it from:
<https://www.kaggle.com/datasets/apollo2506/eurosat-dataset

Dataset used: **EuroSAT**

Dataset details:

- Satellite: Sentinel-2
- Bands: 13
- Classes: 10
- Format: TIFF

Classes:

1. AnnualCrop
2. Forest
3. HerbaceousVegetation
4. Highway
5. Industrial
6. Pasture
7. PermanentCrop
8. Residential
9. River
10. SeaLake

---

# 🛠 Tech Stack

- Python
- PyTorch
- Streamlit
- Rasterio
- NumPy
- Pandas
- Matplotlib
- Plotly
- Scikit-learn

---

# ⚙ Installation

Clone the repository:

```bash
git clone <your-repository-link>
cd DS
```

Create virtual environment:

```bash
python -m venv venv
```

Activate environment:

### Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install torch torchvision rasterio numpy pandas matplotlib plotly scikit-learn streamlit seaborn
```

---

# ▶ Run Project

Train model:

```bash
python train.py
```

Evaluate model:

```bash
python evaluate.py
```

Launch Streamlit app:

```bash
streamlit run app.py
```

---

# 📈 Model Performance

Model Accuracy: **96.52%**

Classification Results:

| Class | Accuracy |
|---|---|
| AnnualCrop | 96.51% |
| Forest | 99.48% |
| HerbaceousVegetation | 95.75% |
| Highway | 91.24% |
| Industrial | 95.66% |
| Pasture | 97.22% |
| PermanentCrop | 93.28% |
| Residential | 98.02% |
| River | 97.59% |
| SeaLake | 99.82% |

---

# 🌱 NDVI Formula

NDVI is calculated using:

\[
NDVI = (NIR - Red) / (NIR + Red)
\]

Where:

- NIR = Band 8
- Red = Band 4

Used for vegetation health analysis.

---

# 👨‍💻 Contributors

### Isha Dave and Shubh Vachhani
Worked on:

- Model building
- Training pipeline
- Evaluation
- Streamlit dashboard
- Dataset preprocessing
- Testing
- UI improvements
- Integration

---

# 🔮 Future Improvements

- Grad-CAM visualization
- Better CNN architecture
- Transfer learning (ResNet)
- Deployment on cloud
- Real-time satellite feed integration

---

# 📜 License

This project is for academic and educational purposes.

---

# 🤝 Acknowledgment

Special thanks to:

- EuroSAT Dataset creators
- Sentinel-2 mission
- Open-source AI community
