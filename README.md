# Colorectal Cancer Detection from CT Scan Images using Deep Learning

Final Year Engineering Project — Binary classification (Normal vs Cancer) using MobileNetV2 and Transfer Learning.

---

## Project Overview

- **Objective:** Classify 2D CT scan slices as Normal (0) or Cancer (1)
- **Model:** MobileNetV2 (ImageNet pretrained) + custom classification head
- **Stack:** Flask (backend), HTML/CSS/JS (frontend), TensorFlow/Keras (ML)
- **Requirements:** CPU only — no GPU needed

---

## Folder Structure

```
ct_cancer_project/
├── dataset/
│   ├── train/
│   │   ├── normal/    ← Place normal CT images here
│   │   └── cancer/    ← Place cancer CT images here
│   └── test/
│       ├── normal/
│       └── cancer/
├── model/
│   ├── train_model.py   ← Training script
│   └── ct_model.h5      ← Generated after training
├── templates/
│   └── index.html
├── static/
│   ├── style.css
│   ├── script.js
│   └── uploads/
├── app.py
├── requirements.txt
└── README.md
```

---

## Step-by-Step Instructions

### 1. Create Virtual Environment (Recommended)

**Windows (PowerShell):**
```powershell
cd ct_cancer_project
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```cmd
cd ct_cancer_project
python -m venv venv
venv\Scripts\activate.bat
```

**Linux/Mac:**
```bash
cd ct_cancer_project
python -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare Dataset

1. Create the folders as shown above.
2. Add CT scan images:
   - `dataset/train/normal/` — normal colon CT slices
   - `dataset/train/cancer/` — cancer colon CT slices
   - `dataset/test/normal/` — test normal images
   - `dataset/test/cancer/` — test cancer images

3. Supported formats: PNG, JPG, JPEG  
4. Use a 70–80% train / 20–30% test split. For small datasets, 50–100+ images per class is a good start.

### 4. Train the Model

```bash
python model/train_model.py
```

- Training uses MobileNetV2 with frozen base layers.
- Default: 8 epochs (edit `EPOCHS` in `train_model.py` for 5–10).
- Model is saved as `model/ct_model.h5`.
- Metrics (Accuracy, Precision, Recall, F1, Confusion Matrix) are printed in the terminal and saved to `model/metrics.txt`.

### 5. Run the Web Application

```bash
python app.py
```

- Open a browser and go to: **http://127.0.0.1:5000**
- Upload a CT scan image and click **Analyze Image** to get the prediction.

---

## Dataset Sources (Optional)

If you don’t have your own data yet, you can use public datasets such as:

- **TCIA (The Cancer Imaging Archive):** Colorectal CT images  
- **Kaggle:** Search for “CT colon” or “colorectal cancer” datasets  

Organize images as described in **Step 3** before training.

---

## API

### POST `/predict`

- **Input:** `multipart/form-data` with field `image` (file)
- **Response:**
```json
{
  "result": "Normal" | "Cancer Detected",
  "confidence": 87.5,
  "is_cancer": false,
  "raw_score": 0.12
}
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `Model not found` | Run `python model/train_model.py` first. |
| `No images in dataset` | Add images to `train/normal` and `train/cancer`. |
| TensorFlow slow on CPU | Reduce `BATCH_SIZE` in `train_model.py` (e.g. 16). |
| Port 5000 in use | Edit `port=5000` in `app.py` to another port. |

---

## License

For educational use. Not intended for clinical diagnosis.
