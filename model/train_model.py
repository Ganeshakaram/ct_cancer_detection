"""
Colorectal Cancer Detection - Model Training Script
Uses MobileNetV2 with Transfer Learning for binary classification (Normal vs Cancer)
"""

import os
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import tensorflow as tf

# Set memory growth for GPU (if available) - helps on laptops
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
TRAIN_DIR = os.path.join(DATASET_DIR, 'train')
TEST_DIR = os.path.join(DATASET_DIR, 'test')
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'model', 'ct_model.h5')

# Hyperparameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 8  # 5-10 as specified
LEARNING_RATE = 0.0001


def create_model():
    """Create MobileNetV2 model with transfer learning."""
    # Load MobileNetV2 base
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    # Freeze base layers
    base_model.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=base_model.input, outputs=x)
    
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def get_data_generators():
    """Create ImageDataGenerators for training and testing."""
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',  # 0=normal, 1=cancer
        shuffle=True
    )
    
    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )
    
    return train_generator, test_generator


def evaluate_model(model, test_generator):
    """Calculate and display evaluation metrics."""
    # Reset generator
    test_generator.reset()
    
    # Get predictions
    predictions = model.predict(test_generator, verbose=1)
    y_pred = (predictions > 0.5).astype(int).flatten()
    y_true = test_generator.classes
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    
    print("\n" + "="*50)
    print("MODEL EVALUATION METRICS")
    print("="*50)
    print(f"Accuracy:  {accuracy*100:.2f}%")
    print(f"Precision: {precision*100:.2f}%")
    print(f"Recall:    {recall*100:.2f}%")
    print(f"F1 Score:  {f1*100:.2f}%")
    print("\nConfusion Matrix:")
    print("              Predicted")
    print("              Normal  Cancer")
    print(f"Actual Normal   {cm[0][0]:5d}   {cm[0][1]:5d}")
    print(f"       Cancer   {cm[1][0]:5d}   {cm[1][1]:5d}")
    print("="*50)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm
    }


def train():
    """Main training function."""
    print("Checking dataset...")
    if not os.path.exists(TRAIN_DIR):
        print(f"Error: Training directory not found: {TRAIN_DIR}")
        return
    
    train_normal = os.path.join(TRAIN_DIR, 'normal')
    train_cancer = os.path.join(TRAIN_DIR, 'cancer')
    
    if not os.path.exists(train_normal) or not os.path.exists(train_cancer):
        print("Error: Create dataset/train/normal and dataset/train/cancer folders with images")
        return
    
    n_normal = len([f for f in os.listdir(train_normal) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    n_cancer = len([f for f in os.listdir(train_cancer) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    if n_normal == 0 or n_cancer == 0:
        print("Error: Add CT scan images to dataset/train/normal and dataset/train/cancer")
        print(f"  Found: {n_normal} normal, {n_cancer} cancer images")
        return
    
    print(f"Dataset OK: {n_normal} normal, {n_cancer} cancer training images")
    
    # Create model
    print("\nCreating model...")
    model = create_model()
    model.summary()
    
    # Get data generators
    train_gen, test_gen = get_data_generators()
    
    # Callbacks
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    checkpoint = ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    # Train
    print("\nStarting training...")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=test_gen,
        callbacks=[checkpoint],
        verbose=1
    )
    
    # Load best model and evaluate
    model.load_weights(MODEL_SAVE_PATH)
    metrics = evaluate_model(model, test_gen)
    
    # Save metrics to file for UI display (optional)
    metrics_file = os.path.join(BASE_DIR, 'model', 'metrics.txt')
    with open(metrics_file, 'w') as f:
        f.write(f"Accuracy: {metrics['accuracy']*100:.2f}%\n")
        f.write(f"Precision: {metrics['precision']*100:.2f}%\n")
        f.write(f"Recall: {metrics['recall']*100:.2f}%\n")
        f.write(f"F1 Score: {metrics['f1_score']*100:.2f}%\n")
    
    print(f"\nModel saved to: {MODEL_SAVE_PATH}")
    print("Training complete!")


if __name__ == '__main__':
    train()
