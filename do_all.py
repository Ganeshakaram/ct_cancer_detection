"""
Run everything: create dummy dataset (if empty), train model (if missing),
then start Flask app. Use after: pip install -r requirements.txt
"""
import os
import subprocess
import sys

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_TRAIN = os.path.join(PROJECT_DIR, "dataset", "train")
MODEL_FILE = os.path.join(PROJECT_DIR, "model", "ct_model.h5")

def run(cmd, cwd=None):
    cwd = cwd or PROJECT_DIR
    print(f"\n>> {cmd}\n")
    r = subprocess.run(cmd, shell=True, cwd=cwd)
    if r.returncode != 0:
        print(f"Command failed with code {r.returncode}")
        sys.exit(r.returncode)

def main():
    os.chdir(PROJECT_DIR)
    # 1) Dummy dataset if no images
    normal_dir = os.path.join(DATASET_TRAIN, "normal")
    cancer_dir = os.path.join(DATASET_TRAIN, "cancer")
    has_images = (
        os.path.isdir(normal_dir) and len([f for f in os.listdir(normal_dir) if f.endswith((".jpg", ".jpeg", ".png"))]) > 0
        and os.path.isdir(cancer_dir) and len([f for f in os.listdir(cancer_dir) if f.endswith((".jpg", ".jpeg", ".png"))]) > 0
    )
    if not has_images:
        print("Creating dummy dataset...")
        run(f'"{sys.executable}" create_dummy_dataset.py')
    else:
        print("Dataset already has images, skipping dummy creation.")

    # 2) Train if no model
    if not os.path.isfile(MODEL_FILE):
        print("Training model...")
        run(f'"{sys.executable}" model/train_model.py')
    else:
        print("Model already exists, skipping training.")

    # 3) Start Flask app
    print("Starting Flask app at http://127.0.0.1:5000")
    run(f'"{sys.executable}" app.py')

if __name__ == "__main__":
    main()
