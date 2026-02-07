import os
import sys
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models, Input

# ==========================================
# 1. DEFINE MODEL ARCHITECTURE (The Blueprint)
# ==========================================
# We must define the ResNet here so Keras knows what to build.

def res_block(x, filters, stride=1):
    shortcut = x
    x = layers.Conv2D(filters, (3,3), strides=stride, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(filters, (3,3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, (1,1), strides=stride, padding='same')(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    
    x = layers.Add()([x, shortcut])
    x = layers.Activation('relu')(x)
    return x

def build_resnet(input_shape, num_classes):
    inputs = Input(shape=input_shape)
    
    x = layers.Conv2D(32, (3,3), padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2,2))(x)

    x = res_block(x, 64)
    x = res_block(x, 64)
    x = layers.MaxPooling2D((2,2))(x)

    x = res_block(x, 128)
    x = res_block(x, 128)
    x = layers.MaxPooling2D((2,2))(x)

    x = res_block(x, 256)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return models.Model(inputs=inputs, outputs=outputs)

# ==========================================
# 2. PREDICTION LOGIC
# ==========================================

def predict_audio(file_path):
    # 1. Build the empty model shell
    model = build_resnet((128, 130, 1), 8)
    
    # 2. Load the trained weights into the shell
    try:
        model.load_weights('model.weights.h5')
    except Exception:
        print("Error: Could not find 'model.weights.h5' in this folder.")
        return

    # 3. Process the audio file
    try:
        audio, sr = librosa.load(file_path, duration=3, offset=0.5)
        
        # Convert to Mel-Spectrogram
        spectrogram = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
        log_spec = librosa.power_to_db(spectrogram, ref=np.max)
        
        # Pad or Trim to width 130
        target_width = 130
        if log_spec.shape[1] < target_width:
            pad_width = target_width - log_spec.shape[1]
            log_spec = np.pad(log_spec, ((0, 0), (0, pad_width)), mode='constant')
        else:
            log_spec = log_spec[:, :target_width]
            
        # Reshape for the model (Batch, Height, Width, Channels)
        model_input = np.expand_dims(log_spec, axis=0)
        model_input = np.expand_dims(model_input, axis=-1)
        
        # 4. Predict
        prediction = model.predict(model_input, verbose=0)
        class_idx = np.argmax(prediction)
        confidence = prediction[0][class_idx]
        
        emotions = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
        result = emotions[class_idx].upper()
        
        print("-" * 30)
        print(f"File: {file_path}")
        print(f"Emotion: {result}")
        print(f"Confidence: {confidence * 100:.2f}%")
        print("-" * 30)

    except Exception as e:
        print(f"Error processing audio: {e}")

# ==========================================
# 3. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    # Check if a filename was provided in the command line
    if len(sys.argv) < 2:
        print("Usage: python inference.py <audio_filename.wav>")
    else:
        # Run prediction on the provided file
        predict_audio(sys.argv[1])