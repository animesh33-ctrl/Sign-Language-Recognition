# Sign Language Recognition

A deep learning project for real-time American Sign Language (ASL) recognition using PyTorch and EfficientNet.

## Project Overview

This project implements a sign language recognition system capable of recognizing 39 different ASL signs including:

- Letters (A-Z)
- Numbers (0-9)
- Special signs ('space', 'del', 'nothing')

## Model Architecture

The system uses a custom CNN architecture (`SignEfficientNetConv`) that combines:

- EfficientNet-B0 as the backbone feature extractor
- Custom convolutional layers for feature refinement
- Fully connected layers for classification

## Directory Structure

```
├── asl_dataset/           # Raw dataset organized by classes
├── asl_dataset_split/     # Train/Val/Test split data
├── CheckPoints/           # Saved model checkpoints
├── Metrics/              # Training metrics and evaluation results
├── model.py              # Model architecture definition
├── train.py             # Training script using PyTorch Lightning
├── webcam_inference.py  # Real-time inference using webcam
└── train_model*.ipynb   # Training notebooks with experiments
```

## Setup and Installation

1. Clone the repository
2. Install dependencies:

```sh
pip install torch torchvision pytorch-lightning opencv-python mediapipe
```

## Training

To train the model from scratch:

```sh
python train.py --data_dir ./asl_dataset_split --batch_size 128 --max_epochs 150
```

Key training features:

- Mixed precision training
- Learning rate scheduling
- Data augmentation
- Model checkpointing
- Metric logging

## Real-time Inference

To run real-time inference using your webcam:

```sh
python webcam_inference.py
```

## Dataset

The dataset consists of ASL signs captured across different:

- Lighting conditions
- Backgrounds
- Hand positions
- Users

## Results

The model achieves:

- Training accuracy: ~98%
- Validation accuracy: ~95%
- Real-time inference at 30+ FPS

## License

MIT License
