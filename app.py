"""
Colorectal Cancer Detection - Flask Backend
CT Scan Image Classification (Normal vs Cancer)
"""

import os
import uuid
from flask import Flask, render_template, request, jsonify
from PIL import Image
import numpy as np
from tensorflow.keras.models import load_model

# ===============================
# Flask App Initialization
# ===============================
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# ===============================
# Paths & Constants
# ===============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'ct_model.h5')
UPLOAD_DIR = os.path.join(BASE_DIR, 'static', 'uploads')
METRICS_FILE = os.path.join(BASE_DIR, 'model', 'metrics.txt')

# ===============================
# Global Variables
# ===============================
model = None  # Loaded model object

# ===============================
# Helper Functions
# ===============================

def load_trained_model():
    """Load the trained model into memory."""
    global model
    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
        return True
    return False


def get_model_metrics():
    """Read model performance metrics from file (if available)."""
    metrics = {
        'accuracy': None,
        'precision': None,
        'recall': None,
        'f1_score': None,
        'available': False
    }

    if os.path.exists(METRICS_FILE):
        try:
            with open(METRICS_FILE, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line.startswith('Accuracy:'):
                        metrics['accuracy'] = line.replace('Accuracy:', '').strip()
                    elif line.startswith('Precision:'):
                        metrics['precision'] = line.replace('Precision:', '').strip()
                    elif line.startswith('Recall:'):
                        metrics['recall'] = line.replace('Recall:', '').strip()
                    elif line.startswith('F1 Score:'):
                        metrics['f1_score'] = line.replace('F1 Score:', '').strip()

            metrics['available'] = all([
                metrics['accuracy'], 
                metrics['precision'], 
                metrics['recall'], 
                metrics['f1_score']
            ])
        except Exception:
            pass

    return metrics


def preprocess_image(image_path):
    """Preprocess image for model inference."""
    img = Image.open(image_path)

    # Convert to RGB if necessary (handles grayscale CT scans)
    if img.mode != 'RGB':
        img = img.convert('RGB')

    img = img.resize((224, 224))
    img_array = np.array(img)

    # Normalize (divide by 255)
    img_array = img_array / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    return img_array

# ===============================
# Flask Routes
# ===============================

@app.route('/')
def home():
    """Serve home page with optional metrics."""
    metrics = get_model_metrics()
    return render_template('index.html', metrics=metrics)


@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and return prediction."""
    global model

    # Check if file provided
    if 'image' not in request.files and 'file' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files.get('image') or request.files.get('file')

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    # Validate file extension
    allowed = {'png', 'jpg', 'jpeg', 'bmp'}
    ext = file.filename.rsplit('.', 1)[-1].lower() if '.' in file.filename else ''
    if ext not in allowed:
        return jsonify({'error': 'Invalid file type. Use PNG, JPG, or JPEG.'}), 400

    # Load model if not loaded
    if model is None:
        if not load_trained_model():
            return jsonify({'error': 'Model not found. Train the model first (see README).'}), 503

    # Ensure upload directory exists
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    # Save temporarily with unique name
    temp_filename = f"{uuid.uuid4().hex}.{ext}"
    temp_path = os.path.join(UPLOAD_DIR, temp_filename)

    try:
        # Save file
        file.save(temp_path)

        # Preprocess
        img_array = preprocess_image(temp_path)

        # Predict
        prediction = model.predict(img_array, verbose=0)[0][0]

        # Determine result
        if prediction > 0.5:
            result = "Cancer Detected"
            is_cancer = True
        else:
            result = "Normal"
            is_cancer = False

        # Confidence percentage
        confidence = float(prediction) * 100 if is_cancer else (1 - float(prediction)) * 100

        return jsonify({
            'result': result,
            'confidence': round(confidence, 2),
            'is_cancer': is_cancer,
            'raw_score': float(prediction)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

    finally:
        # Clean up temp file
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

# ===============================
# Main Entry
# ===============================
if __name__ == '__main__':
    load_trained_model()
    app.run(debug=True, host='0.0.0.0', port=5000)