import os
import base64
import numpy as np
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from ultralytics import YOLO
from PIL import Image

app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB limit

# Ensure folders exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Load the YOLOv8 model
model = YOLO('best.pt')

# ─── OOD / Entropy Helpers ───────────────────────────────────────────────────

def entropy(probs):
    """Calculate entropy of a probability distribution."""
    return -np.sum(probs * np.log(probs + 1e-9))

def predict_with_entropy(results, entropy_threshold=0.4, confidence_threshold=0.4):
    """
    Run OOD detection on YOLO classification results.
    Returns (predicted_class, confidence, is_unidentified)
    """
    probs_tensor = results[0].probs.data.cpu().numpy()  # all class probabilities
    h = entropy(probs_tensor)

    pred_class  = results[0].names[results[0].probs.top1]
    confidence  = results[0].probs.top1conf.item()

    # Always return the top predicted class, but flag if uncertain
    is_unidentified = h > entropy_threshold or confidence < confidence_threshold
    return pred_class, confidence, is_unidentified

# ─────────────────────────────────────────────────────────────────────────────


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/view-history')
def view_history_page():
    return redirect(url_for('view_history'))


@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        # Check if the post request has the file part
        if 'file' not in request.files:
            return redirect(request.url)

        file = request.files['file']

        if file.filename == '':
            return redirect(request.url)

        if file:
            # Save the uploaded file
            filename = secure_filename(file.filename)
            upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(upload_path)

            # Perform prediction
            results = model.predict(upload_path, save=True, imgsz=640, conf=0.5)

            # ── Apply entropy-based OOD detection ──
            pred_class, confidence, is_unidentified = predict_with_entropy(
                results,
                entropy_threshold=0.4,
                confidence_threshold=0.4
            )

            # Save the result image
            result_filename = f"result_{filename}"
            result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)

            with open(result_path, 'w') as result_file:
                result_file.write(str(confidence))

            # Save the result image
            if hasattr(results[0], 'save'):
                results[0].save(result_path)
            else:
                Image.open(upload_path).save(result_path)

            return render_template('index.html',
                                   uploaded_image=upload_path,
                                   result_image=result_path,
                                   prediction=pred_class,
                                   confidence=f"{confidence:.2f}",
                                   is_unidentified=is_unidentified)

    return render_template('index.html')


@app.route('/history')
def view_history():
    images = []
    for filename in os.listdir(app.config['UPLOAD_FOLDER']):
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        try:
            with open(filepath, 'rb') as image_file:
                image_data = base64.b64encode(image_file.read()).decode('utf-8')
            with open(os.path.join(app.config['RESULT_FOLDER'], f"result_{filename}"), 'r') as result_file:
                confidence = result_file.read().strip()
            images.append({
                'image': image_data,
                'filename': filename,
                'confidence': confidence
            })
        except Exception as e:
            print(f"Error processing {filename}: {str(e)}")

    return render_template('history.html', images=images)


if __name__ == '__main__':
    app.run(debug=True)