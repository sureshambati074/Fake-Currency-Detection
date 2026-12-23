# Currency Note Authenticity Verification System

A deep learning-powered system for verifying the authenticity of currency notes using computer vision and neural networks.

## Project Overview

This project implements a currency note authentication system that can classify currency notes as either genuine or counterfeit based on image analysis. The system uses a deep convolutional neural network (CNN) built with TensorFlow and provides a user-friendly web interface built with Streamlit.

## Features

- Deep learning-based image classification
- Transfer learning using MobileNetV2 architecture
- Data augmentation for robust training
- Interactive web interface for real-time predictions
- Detailed model performance metrics and visualizations

## Dataset Requirements

For training the model, you'll need a dataset with the following structure:

```
data/
├── train/
│   ├── genuine/
│   │   └── [genuine note images]
│   └── counterfeit/
│       └── [counterfeit note images]
├── valid/
│   ├── genuine/
│   │   └── [genuine note images]
│   └── counterfeit/
│       └── [counterfeit note images]
└── test/
    ├── genuine/
    │   └── [genuine note images]
    └── counterfeit/
        └── [counterfeit note images]
```

### Dataset Recommendations

1. **Image Requirements**:
   - Minimum resolution: 224x224 pixels
   - Format: JPG or PNG
   - Clear, well-lit images
   - Various angles and conditions

2. **Data Distribution**:
   - Recommended minimum: 1000 images per class
   - Balanced class distribution
   - 70/15/15 split for train/validation/test

3. **Augmentation Techniques**:
   - Rotation (±20 degrees)
   - Width/height shift
   - Shear transformation
   - Zoom variation
   - Horizontal flip
   - Brightness adjustment

## Installation

Install dependencies:
```bash
pip install -r requirements.txt
```

## Model Training

To train the model:

```bash
python src/train.py --train_dir data/train --valid_dir data/valid --test_dir data/test

### Training Parameters

- `--train_dir`: Path to training data directory
- `--valid_dir`: Path to validation data directory
- `--test_dir`: Path to test data directory
- `--model_path`: Path to save trained model (default: models/currency_classifier.h5)
- `--batch_size`: Batch size for training (default: 32)
- `--epochs`: Number of initial training epochs (default: 50)
- `--fine_tune_epochs`: Number of fine-tuning epochs (default: 20)
- `--learning_rate`: Initial learning rate (default: 0.001)
- `--use_class_weights`: Flag to use class weights for imbalanced data

## Running the Web Application

To start the web interface:

```bash
python app.py
```

The application will be available at `http://localhost:8000`.

## Model Architecture

The system uses a MobileNetV2-based architecture with the following modifications:

1. Base Model: Pre-trained MobileNetV2
2. Additional Layers:
   - Global Average Pooling
   - Dense (1024 units) with ReLU
   - Dropout (0.5)
   - Dense (512 units) with ReLU
   - Dropout (0.3)
   - Output Dense (1 unit) with Sigmoid

## Performance Metrics

The model's performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Training history and metrics are saved as visualizations in the project directory.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- TensorFlow team for the MobileNetV2 implementation
- Streamlit team for the web application framework
- The computer vision community for various best practices and insights

## Contact

For any queries or suggestions, please open an issue in the repository.
