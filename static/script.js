/**
 * Colorectal Cancer Detection - Frontend Script
 * Handles file upload, preview, and prediction display
 */

document.addEventListener('DOMContentLoaded', () => {
    const uploadZone = document.getElementById('uploadZone');
    const fileInput = document.getElementById('fileInput');
    const uploadPlaceholder = document.getElementById('uploadPlaceholder');
    const imagePreview = document.getElementById('imagePreview');
    const previewImg = document.getElementById('previewImg');
    const predictBtn = document.getElementById('predictBtn');
    const resultCard = document.getElementById('resultCard');
    const resultLoading = document.getElementById('resultLoading');
    const resultContent = document.getElementById('resultContent');
    const resultBadge = document.getElementById('resultBadge');
    const confidenceValue = document.getElementById('confidenceValue');

    let selectedFile = null;

    // Click to upload
    uploadZone.addEventListener('click', () => fileInput.click());

    // Prevent default drag behaviors
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        uploadZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    // Drag and drop handlers
    ['dragenter', 'dragover'].forEach(eventName => {
        uploadZone.addEventListener(eventName, () => uploadZone.classList.add('dragover'), false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        uploadZone.addEventListener(eventName, () => uploadZone.classList.remove('dragover'), false);
    });

    uploadZone.addEventListener('drop', (e) => {
        const files = e.dataTransfer.files;
        if (files.length) handleFile(files[0]);
    });

    fileInput.addEventListener('change', (e) => {
        const files = e.target.files;
        if (files.length) handleFile(files[0]);
    });

    function handleFile(file) {
        const valid = ['image/png', 'image/jpeg', 'image/jpg', 'image/bmp'];
        if (!valid.includes(file.type)) {
            alert('Please upload a PNG, JPG, or JPEG image.');
            return;
        }

        if (file.size > 16 * 1024 * 1024) {
            alert('File size must be less than 16MB.');
            return;
        }

        selectedFile = file;

        const reader = new FileReader();
        reader.onload = (e) => {
            previewImg.src = e.target.result;
            uploadPlaceholder.style.display = 'none';
            imagePreview.style.display = 'block';
            predictBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    predictBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        resultCard.style.display = 'block';
        resultLoading.style.display = 'flex';
        resultContent.style.display = 'none';
        predictBtn.disabled = true;

        const formData = new FormData();
        formData.append('image', selectedFile);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            resultLoading.style.display = 'none';
            resultContent.style.display = 'block';

            if (!response.ok) {
                resultBadge.textContent = 'Error';
                resultBadge.className = 'result-badge cancer';
                confidenceValue.textContent = data.error || 'Request failed';
                return;
            }

            resultBadge.textContent = data.result;
            resultBadge.className = data.is_cancer ? 'result-badge cancer' : 'result-badge normal';
            confidenceValue.textContent = data.confidence + '%';

        } catch (err) {
            resultLoading.style.display = 'none';
            resultContent.style.display = 'block';
            resultBadge.textContent = 'Error';
            resultBadge.className = 'result-badge cancer';
            confidenceValue.textContent = 'Network error. Try again.';
        }

        predictBtn.disabled = false;
    });
});
