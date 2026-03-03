"""
Evaluate trained model and save metrics to metrics.txt for UI display.
Run: py -3.11 model/evaluate_and_save_metrics.py
"""

import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'ct_model.h5')
TEST_DIR = os.path.join(BASE_DIR, 'dataset', 'test')
METRICS_FILE = os.path.join(BASE_DIR, 'model', 'metrics.txt')

def main():
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Train first: py -3.11 model/train_model.py")
        return
    if not os.path.exists(TEST_DIR):
        print("Test directory not found.")
        return

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    print("Loading model...")
    model = load_model(MODEL_PATH)
    test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
        TEST_DIR, target_size=(224, 224), batch_size=32,
        class_mode='binary', shuffle=False)
    
    print("Evaluating...")
    test_gen.reset()
    predictions = model.predict(test_gen, verbose=1)
    y_pred = (predictions > 0.5).astype(int).flatten()
    y_true = test_gen.classes

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    with open(METRICS_FILE, 'w') as f:
        f.write(f"Accuracy: {accuracy*100:.2f}%\n")
        f.write(f"Precision: {precision*100:.2f}%\n")
        f.write(f"Recall: {recall*100:.2f}%\n")
        f.write(f"F1 Score: {f1*100:.2f}%\n")
    
    print(f"Metrics saved to {METRICS_FILE}")
    print(f"Accuracy: {accuracy*100:.2f}% | Precision: {precision*100:.2f}% | Recall: {recall*100:.2f}% | F1: {f1*100:.2f}%")

if __name__ == '__main__':
    main()
