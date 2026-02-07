# Speech Emotion Recognition using ResNet

**Name:**  DEVANSH BAJPAI
**ID:** 2025AAIS0105P

## Project Overview
This project implements a Deep Learning model to classify speech audio into 8 emotions: Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, and Surprised. The model uses the RAVDESS dataset.

## Model Performance
- **Final Test Accuracy:** 75.00%
- **Architecture:** Custom ResNet (Residual Network)
- **Input Features:** Mel-Spectrograms (128 Mel bands)

## Training Details
- **Data Processing:**
  - Audio duration fixed to 3 seconds.
  - Converted to Mel-Spectrograms.
  - Log-scale conversion (dB).
  - Resized to shape (128, 130, 1).
- **Augmentation/Strategy:**
  - Stratified Train/Val/Test split (80/10/10).
  - Class weights handled via stratification.
- **Hyperparameters:**
  - Optimizer: Adam (lr=0.001) with ReduceLROnPlateau.
  - Batch Size: 32.
  - Loss Function: Categorical Crossentropy.
  - Early Stopping: Patience of 12 epochs.

## How to Run

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt