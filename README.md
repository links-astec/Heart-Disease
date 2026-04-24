# ❤️ Heart Disease Prediction with Neural Networks (TinyML Ready)

This project builds an enhanced neural network model to predict heart disease using clinical data. It includes full preprocessing, feature engineering, hyperparameter tuning, and deployment-ready TensorFlow Lite export for embedded systems (TinyML / Arduino).

---

## 📌 Overview

- Dataset: `heart.csv` (918 samples, 11 core features)
- Goal: Binary classification (Heart Disease: Yes/No)
- Model: Tuned Deep Neural Network (Keras)
- Deployment: Quantized TensorFlow Lite model + Arduino-compatible header

---

## ⚙️ Features

### 🧹 Data Preprocessing
- Handling invalid zero values (e.g., Cholesterol, RestingBP)
- Missing value indicators
- Median imputation
- Outlier removal using lenient IQR (3.0)

### 🧠 Feature Engineering
- Medical risk indicators:
  - Age groups
  - Cholesterol categories
  - Blood pressure levels
  - Heart rate anomalies
- Interaction features:
  - Age × Cholesterol
  - Age × MaxHR
  - MaxHR × Oldpeak
- Polynomial features:
  - Age²
  - Cholesterol²

### 🔄 Data Balancing & Scaling
- SMOTE for class imbalance
- MinMaxScaler normalization

---

## 🤖 Model

### Architecture
- 2–3 hidden layers (tuned)
- Dense + BatchNormalization + Dropout
- L2 Regularization

### Optimization
- Hyperparameter tuning using Keras Tuner (Random Search)

### Training
- Early stopping to prevent overfitting
- Train/Validation/Test split (80/10/10)

---

## 📊 Results

- Test Accuracy: ~83%
- ROC AUC: Strong performance (varies slightly per run)

---

## 📈 Visualizations

Generated plots:
- Cholesterol distribution (before vs after cleaning)
- Training history (accuracy & loss)
- Feature distributions
- Target distribution

---

## 🚀 Deployment (TinyML)

### TensorFlow Lite Conversion
- Model is quantized (int8)
- Size: ~5–15 KB

### Outputs
- `enhanced_heart_snn_quant.tflite`
- `model_data.h` (C++ header for Arduino)

---

## 📂 Project Structure

```
.
├── heart.csv
├── notebook.py
├── enhanced_heart_snn_quant.tflite
├── model_data.h
├── training_history.png
├── cholesterol_cleaning_comparison.png
├── feature_distributions.png
└── README.md
```

---

## 🛠️ Installation

```
pip install pandas numpy scikit-learn imbalanced-learn tensorflow matplotlib keras-tuner
```

---

## ▶️ Usage

1. Place `heart.csv` in the project directory  
2. Run the script:
```
python notebook.py
```

---

## ⚠️ Notes

- Zero values may represent missing medical data
- Cleaning improves realism but may reduce accuracy

---

## 📜 License

MIT License
