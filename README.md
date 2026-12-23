# Fake Currency Detection Using Deep Learning

A deep learning-based web application that classifies Indian currency images as **Genuine** or **Counterfeit** using MobileNetV2 and Streamlit.

## 🚀 Live Demo

[Open Fake Currency Detection App](https://sureshambati074-fake-currency-detection-app-qkmkac.streamlit.app/)

## 📌 Project Overview

This project uses transfer learning with MobileNetV2 to classify uploaded Indian currency images into two categories:

- Genuine
- Counterfeit

Users can upload an image through a Streamlit interface and receive a model prediction with a confidence score.

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- MobileNetV2
- Streamlit
- NumPy
- Pillow
- Scikit-learn

## 🧠 Model Details

| Parameter | Value |
|---|---|
| Model architecture | MobileNetV2 |
| Learning approach | Transfer Learning |
| Image size | 160 × 160 |
| Number of classes | 2 |
| Batch size | 4 |
| Maximum epochs | 8 |
| Dataset images | 3,960 originally |
| Test images | 664 |

## 📊 Model Performance

The model achieved **89.31% test accuracy** on the prepared test dataset.

| Metric | Counterfeit | Genuine |
|---|---:|---:|
| Precision | 93% | 86% |
| Recall | 85% | 93% |
| F1-score | 89% | 90% |

### Confusion Matrix

| Actual / Predicted | Counterfeit | Genuine |
|---|---:|---:|
| Counterfeit | 283 | 49 |
| Genuine | 22 | 310 |

## 📂 Project Structure

```text
Fake-Currency-Detection/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   └── currency_classifier.keras
│
└── src/
    └── train.py
```

The dataset is excluded from the GitHub repository.

## ⚙️ Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/sureshambati074/Fake-Currency-Detection.git
```

### 2. Open the project folder

```bash
cd Fake-Currency-Detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## 🔍 Application Features

- Upload Indian currency images.
- Deep learning-based image classification.
- Genuine or counterfeit prediction.
- Model confidence score.
- Interactive Streamlit interface.

## ⚠️ Disclaimer

This project is an educational prototype developed for deep learning experimentation. Its predictions are based on the training dataset and are not a reliable or certified method of authenticating banknotes. It should not be used for financial decisions.

## 👨‍💻 Author

**Suresh Ambati**

GitHub: [sureshambati074](https://github.com/sureshambati074)
