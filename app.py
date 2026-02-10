import os
import io
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
from flask import Flask, request, render_template_string
import base64

IMG_SIZE = 128
MODEL_PATH = 'model/model.h5'
app = Flask(__name__)

# Map 6 classes to Organic/Inorganic
class_to_type = {
    "cardboard": "Organic",
    "paper": "Organic",
    "glass": "Inorganic",
    "metal": "Inorganic",
    "plastic": "Inorganic",
    "trash": "Inorganic"
}

class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

# -------------------- POLISHED INDEX_HTML --------------------
INDEX_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI Waste Sorter</title>
<script src="https://cdn.tailwindcss.com"></script>
<style>.inter-font { font-family: 'Inter', sans-serif; }</style>
</head>
<body class="bg-gray-50 flex items-center justify-center min-h-screen inter-font p-4">
<div class="w-full max-w-md bg-white shadow-xl rounded-2xl p-8 space-y-6">
    <h1 class="text-3xl font-bold text-center text-gray-800">Smart Waste Sorter</h1>
    <p class="text-center text-gray-500">Upload an image to classify it as Organic or Inorganic.</p>

    <form action="/classify" method="post" enctype="multipart/form-data" class="space-y-4">
        <input type="file" name="file" required 
               class="w-full text-gray-500 file:mr-4 file:py-2 file:px-4 file:rounded-full file:border-0 file:text-sm file:font-semibold file:bg-green-100 file:text-green-700 hover:file:bg-green-200 cursor-pointer">
        <button type="submit" 
                class="w-full bg-green-600 hover:bg-green-700 text-white font-bold py-2 px-4 rounded-xl transition duration-150 shadow-md hover:shadow-lg">
            Classify Waste
        </button>
    </form>

    {% if classification_result %}
    <div class="mt-6 p-4 rounded-xl border-4 {% if 'Organic' in classification_result %}border-yellow-500 bg-yellow-50{% else %}border-blue-500 bg-blue-50{% endif %}">
        <h3 class="text-lg font-semibold text-gray-700 mb-2">Classification Result:</h3>
        <p class="text-2xl font-extrabold {% if 'Organic' in classification_result %}text-yellow-700{% else %}text-blue-700{% endif %}">
            {{ classification_result }}
        </p>
    </div>
    <div class="mt-2 text-sm text-gray-500 italic">
        ⚠️ Note: The model classifies the most dominant waste in the image. Mixed waste may not be fully recognized.
    </div>
    {% endif %}

    {% if image_data %}
    <div class="mt-6">
        <h3 class="text-lg font-semibold text-gray-700 mb-2">Uploaded Image Preview:</h3>
        <img src="data:image/jpeg;base64,{{ image_data }}" alt="Uploaded Image" 
             class="w-full h-auto rounded-lg shadow-inner border border-gray-200">
    </div>
    {% endif %}

    {% if error %}
    <div class="mt-6 p-4 rounded-xl border-4 border-red-500 bg-red-50 text-red-700 font-semibold">
        Error: {{ error }}
    </div>
    {% endif %}

    <hr class="border-gray-200">
    <p class="text-xs text-center text-gray-400">
        Model size: {{ model_size_kb }} KB | 6 waste categories | For educational purposes
    </p>
</div>
</body>
</html>
"""

# -------------------- END POLISHED HTML --------------------

# Global model variable
model = None
model_size_kb = 0

def load_model_from_file():
    global model, model_size_kb
    if not os.path.exists(MODEL_PATH):
        print("Model file not found!")
        model = None
        return
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        model_size_kb = os.path.getsize(MODEL_PATH)/1024
        print(f"Model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"Could not load model: {e}")
        model = None

def preprocess_image(image_file):
    img = Image.open(image_file).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.expand_dims(np.asarray(img)/255.0, axis=0)
    return img_array

def classify_image(processed_image):
    global model
    if model is None:
        return "No model loaded. Install or create model.h5 first."
    preds = model.predict(processed_image)
    predicted_index = np.argmax(preds[0])
    predicted_class = class_names[predicted_index]
    predicted_type = class_to_type.get(predicted_class, "Unknown")
    confidence = preds[0][predicted_index]
    return f"{predicted_class} ({predicted_type}) - Confidence: {confidence:.2f}"

@app.route('/')
def index():
    return render_template_string(INDEX_HTML, model_size_kb=f"{model_size_kb:.1f}")

@app.route('/classify', methods=['POST'])
def classify():
    if 'file' not in request.files:
        return render_template_string(INDEX_HTML, error="No file part in request")
    file = request.files['file']
    if file.filename == '':
        return render_template_string(INDEX_HTML, error="No selected file")
    try:
        file.seek(0)
        img_io = io.BytesIO(file.read())
        img_base64 = base64.b64encode(img_io.getvalue()).decode('utf-8')
        file.seek(0)
        processed_img = preprocess_image(file)
        result = classify_image(processed_img)
        return render_template_string(INDEX_HTML, classification_result=result, image_data=img_base64, model_size_kb=f"{model_size_kb:.1f}")
    except Exception as e:
        return render_template_string(INDEX_HTML, error=f"Error during classification: {e}")

@app.before_request
def initialize():
    load_model_from_file()

if __name__ == '__main__':
    initialize()
    app.run(debug=True)
