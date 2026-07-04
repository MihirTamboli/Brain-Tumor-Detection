# Brain Tumor Detection Using Deep Learning

A machine learning-based application that detects and classifies brain tumors from MRI images using convolutional neural networks (CNNs) and computer vision techniques.

## 📋 Overview

This project implements a deep learning model to automatically detect and classify brain tumors from MRI images. The system can identify four distinct categories:
- **Glioma** - Most common type of brain tumor
- **Meningioma** - Tumor of the membrane surrounding the brain
- **Pituitary** - Tumor of the pituitary gland
- **No Tumor** - Healthy brain scan

## 🎯 Features

- **Deep Learning Model**: Trained CNN model for accurate tumor classification
- **Web Interface**: Flask-based web application for easy image upload and analysis
- **Real-time Prediction**: Instant tumor detection with confidence scores
- **Multiple Tumor Classes**: Classifies between 4 different tumor types
- **Image Preprocessing**: Automatic normalization and resizing of MRI images (128×128)
- **GPU Support**: Optional CUDA support for faster inference

## 📁 Project Structure

```
Brain-Tumor-Detection/
├── main.py                                          # Flask application
├── brain_tumour_detection_using_deep_learning.ipynb # Training notebook
├── models/                                          # Trained model directory
│   └── model.h5                                    # Pre-trained Keras model
├── templates/                                       # HTML templates
│   └── index.html                                  # Web interface
├── uploads/                                         # Uploaded images directory
├── settings.json                                    # Configuration settings
├── requirements.txt                                 # Project dependencies
└── README.md                                        # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.7+
- pip (Python package manager)
- Virtual environment (recommended)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/MihirTamboli/Brain-Tumor-Detection.git
   cd Brain-Tumor-Detection
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment**
   - **Windows (PowerShell):**
     ```bash
     .\.venv\Scripts\Activate.ps1
     ```
   - **Windows (Command Prompt):**
     ```bash
     .\.venv\Scripts\activate.bat
     ```
   - **macOS/Linux:**
     ```bash
     source .venv/bin/activate
     ```

4. **Install dependencies**
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. **Download the pre-trained model**
   - Place the trained model file (`model.h5`) in the `models/` directory

### Running the Application

1. **Start the Flask server**
   ```bash
   python main.py
   ```

2. **Open your browser**
   - Navigate to `http://localhost:5000`
   - You should see the Brain Tumor Detection interface

3. **Upload an MRI image**
   - Click the upload button
   - Select an MRI image from your computer
   - The model will analyze it and display the results

## 📊 How It Works

### Model Architecture
The project uses a Convolutional Neural Network (CNN) trained on labeled MRI images to extract features and classify brain tumors.

### Prediction Pipeline
1. **Image Upload**: User uploads an MRI image through the web interface
2. **Preprocessing**: Image is resized to 128×128 and normalized (pixel values divided by 255)
3. **Feature Extraction**: CNN processes the image and extracts relevant features
4. **Classification**: Model outputs probability scores for each tumor class
5. **Results**: Most probable class is displayed with confidence percentage

### Supported Input
- **Format**: PNG, JPG, JPEG, and other image formats
- **Size**: Automatically resized to 128×128 pixels
- **Type**: Grayscale or color MRI brain images

## 📚 Training

The model was trained using the Jupyter notebook:
```
brain_tumour_detection_using_deep_learning.ipynb
```

This notebook includes:
- Data loading and exploration
- Image preprocessing pipeline
- CNN model architecture definition
- Model training with validation
- Performance evaluation and metrics

## 🔧 Technologies Used

- **Deep Learning**: TensorFlow/Keras
- **Web Framework**: Flask
- **Image Processing**: Python Imaging Library (PIL)
- **Numerical Computing**: NumPy
- **Computer Vision**: OpenCV (if applicable)

## 📦 Dependencies

See `requirements.txt` for the complete list. Key dependencies include:
- tensorflow
- flask
- numpy
- pillow

## ⚠️ Important Notes

- The pre-trained model file (`models/model.h5`) is required to run the application
- If TensorFlow is not installed, run: `pip install tensorflow`
- For faster inference on GPU, ensure CUDA is properly configured
- GPU inference can be disabled by setting `CUDA_VISIBLE_DEVICES="-1"` (already configured in main.py)

## 📈 Model Performance

The model achieves high accuracy in detecting and classifying brain tumors. For detailed performance metrics and validation results, refer to the training notebook.

## 🤝 Contributing

Contributions are welcome! If you find any issues or want to improve the project:
1. Fork the repository
2. Create a new branch for your feature
3. Make your changes and commit
4. Push to your branch
5. Open a Pull Request

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 👨‍💼 Author

**Mihir Tamboli**  
GitHub: [@MihirTamboli](https://github.com/MihirTamboli)

## 📧 Contact

For questions or suggestions, feel free to open an issue on the GitHub repository.

---

## ⚡ Quick Start Command

```bash
# One-liner setup (Windows PowerShell)
git clone https://github.com/MihirTamboli/Brain-Tumor-Detection.git && cd Brain-Tumor-Detection && python -m venv .venv && .\.venv\Scripts\Activate.ps1 && pip install --upgrade pip && pip install -r requirements.txt

# Then run the application
python main.py
```

**Note**: Make sure to place the trained model (`model.h5`) in the `models/` directory before running the application.
