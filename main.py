from flask import Flask, render_template, request, send_from_directory
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

try:
    # TensorFlow can be a heavy dependency and may not be installed in the user's env.
    # Provide a clear error if it's missing so the user knows how to proceed.
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.image import load_img, img_to_array
    import numpy as np
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "TensorFlow is not installed in this environment.\n"
        "Install the project's dependencies and try again.\n\n"
        "Recommended (create and activate a virtual environment first):\n"
        "python -m venv .venv; .\.venv\Scripts\Activate.ps1; python -m pip install --upgrade pip;\n"
        "python -m pip install -r ..\requirements.txt\n\n"
        "Or install only TensorFlow: python -m pip install tensorflow\n"
    ) from e


app = Flask(__name__)

# Load the trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'model.h5')
try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Make sure you've downloaded or placed the trained model at this path.")
    model = load_model(MODEL_PATH)
except Exception as e:
    raise RuntimeError(
        f"Failed to load the Keras model from '{MODEL_PATH}'.\n"
        "If TensorFlow is not installed you'll see a different error earlier.\n"
        "Possible causes: missing file, corrupted model, or incompatible TensorFlow/Keras versions.\n"
        f"Original error: {e}\n"
    ) from e

# Class labels
class_labels = ['glioma', 'notumor','meningioma', 'pituitary']
#class_labels = ['glioma', 'meningioma','notumor', 'pituitary']

# Define the uploads folder
UPLOAD_FOLDER = './uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Helper function to predict tumor type
def predict_tumor(image_path):
    IMAGE_SIZE = 128
    img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    img_array = img_to_array(img) / 255.0  # Normalize pixel values
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    confidence_score = np.max(predictions, axis=1)[0]

    if class_labels[predicted_class_index] == 'notumor':
        return "No Tumor", confidence_score
    else:
        return f"Tumor: {class_labels[predicted_class_index]}", confidence_score

# Route for the main page (index.html)
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Handle file upload
        file = request.files['file']
        if file:
            # Save the file
            file_location = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_location)

            # Predict the tumor
            result, confidence = predict_tumor(file_location)

            # Return result along with image path for display
            return render_template('index.html', result=result, confidence=f"{confidence*100:.2f}%", file_path=f'/uploads/{file.filename}')

    return render_template('index.html', result=None)

# Route to serve uploaded files
@app.route('/uploads/<filename>')
def get_uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True)
