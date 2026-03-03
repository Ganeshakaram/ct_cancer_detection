"""
Download and prepare Colon Cancer dataset from Kaggle using kagglehub.
Organizes images into dataset/train/{normal,cancer} and dataset/test/{normal,cancer}

Kaggle setup (one-time):
  1. Go to Kaggle.com -> Account -> Create New API Token
  2. Save kaggle.json to C:\\Users\\<you>\\.kaggle\\kaggle.json
"""

import os
import shutil
import random

# Install if needed: py -3.11 -m pip install kagglehub
try:
    import kagglehub
except ImportError:
    print("Installing kagglehub...")
    import subprocess
    subprocess.check_call(["py", "-3.11", "-m", "pip", "install", "kagglehub"])
    import kagglehub

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
TRAIN_NORMAL = os.path.join(DATASET_DIR, 'train', 'normal')
TRAIN_CANCER = os.path.join(DATASET_DIR, 'train', 'cancer')
TEST_NORMAL = os.path.join(DATASET_DIR, 'test', 'normal')
TEST_CANCER = os.path.join(DATASET_DIR, 'test', 'cancer')

# Train/test split ratio (80% train, 20% test)
TRAIN_RATIO = 0.8
SEED = 42


def ensure_dirs():
    """Create output directories."""
    for d in [TRAIN_NORMAL, TRAIN_CANCER, TEST_NORMAL, TEST_CANCER]:
        os.makedirs(d, exist_ok=True)


def get_image_files(path):
    """Get all image file paths from a directory (recursive)."""
    exts = {'.png', '.jpg', '.jpeg', '.bmp'}
    files = []
    for root, _, fnames in os.walk(path):
        for f in fnames:
            if os.path.splitext(f)[1].lower() in exts:
                files.append(os.path.join(root, f))
    return files


def explore_structure(download_path):
    """Explore dataset structure and return (normal_files, cancer_files)."""
    normal_files = []
    cancer_files = []
    
    # LC25000: colon_n=normal, colon_aca=cancer. Check known paths first
    for root, dirs, files in os.walk(download_path):
        folder = os.path.basename(root).lower()
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                path = os.path.join(root, f)
                if folder == 'colon_n':
                    normal_files.append(path)
                elif folder == 'colon_aca':
                    cancer_files.append(path)
    
    # Fallback: generic name mappings
    if not normal_files and not cancer_files:
        normal_names = {'normal', 'negative', 'benign', 'colon_n'}
        cancer_names = {'cancer', 'positive', 'malignant', 'colon_aca', 'aca'}
        for root, dirs, files in os.walk(download_path):
            folder = os.path.basename(root).lower()
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    path = os.path.join(root, f)
                    if any(n in folder for n in normal_names) and not any(c in folder for c in cancer_names):
                        normal_files.append(path)
                    elif any(c in folder for c in cancer_names):
                        cancer_files.append(path)
    
    return normal_files, cancer_files


def split_and_copy(normal_files, cancer_files):
    """Split into train/test and copy to our structure."""
    random.seed(SEED)
    random.shuffle(normal_files)
    random.shuffle(cancer_files)
    
    def split(files):
        n = int(len(files) * TRAIN_RATIO)
        return files[:n], files[n:]
    
    train_norm, test_norm = split(normal_files)
    train_canc, test_canc = split(cancer_files)
    
    count = 0
    for src, dst_dir in [
        *[(f, TRAIN_NORMAL) for f in train_norm],
        *[(f, TEST_NORMAL) for f in test_norm],
        *[(f, TRAIN_CANCER) for f in train_canc],
        *[(f, TEST_CANCER) for f in test_canc],
    ]:
        dst = os.path.join(dst_dir, os.path.basename(src))
        if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
            shutil.copy2(src, dst)
        count += 1
    
    print(f"Copied {count} images:")
    print(f"  Train: {len(train_norm)} normal, {len(train_canc)} cancer")
    print(f"  Test:  {len(test_norm)} normal, {len(test_canc)} cancer")


def main():
    # Use Lung & Colon Cancer dataset: colon_n=normal, colon_aca=cancer (5k each)
    print("Downloading andrewmvd/lung-and-colon-cancer-histopathological-images from Kaggle...")
    
    download_path = kagglehub.dataset_download("andrewmvd/lung-and-colon-cancer-histopathological-images")
    print(f"Downloaded to: {download_path}")
    
    ensure_dirs()
    
    normal_files, cancer_files = explore_structure(download_path)
    
    if not normal_files and not cancer_files:
        print("No images found. Check dataset structure.")
        return
    
    print(f"Found: {len(normal_files)} normal, {len(cancer_files)} cancer images")
    
    split_and_copy(normal_files, cancer_files)
    print("\nDataset ready! Run: py -3.11 model/train_model.py")


if __name__ == '__main__':
    main()
