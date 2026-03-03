"""
Creates a minimal dummy dataset so training can run without real CT images.
For demo/submission only. Replace with real dataset for real results.
"""
import os
from PIL import Image
import numpy as np

DATASET_PATH = os.path.join(os.path.dirname(__file__), "dataset", "train")
IMG_SIZE = 224
PER_CLASS = 25  # 25 normal + 25 cancer = 50 images

def main():
    for label, folder in [("normal", "normal"), ("cancer", "cancer")]:
        path = os.path.join(DATASET_PATH, folder)
        os.makedirs(path, exist_ok=True)
        for i in range(PER_CLASS):
            # Simple 224x224 RGB image (placeholder)
            arr = np.random.randint(0, 256, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            img = Image.fromarray(arr)
            img.save(os.path.join(path, f"{label}_{i:02d}.png"))
        print(f"Created {PER_CLASS} images in {path}")
    print("Dummy dataset ready. Run: python model/train_model.py")

if __name__ == "__main__":
    main()
