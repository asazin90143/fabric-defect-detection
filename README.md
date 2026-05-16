# Fabric Defect Detection Web App

An intelligent, real-time, purely client-side web application designed to automatically detect and classify manufacturing defects in fabrics using Edge AI. 

Built with Vanilla HTML, CSS, and JavaScript, the application utilizes **TensorFlow Lite** models running via **Google MediaPipe Tasks Vision**, allowing for high-speed, privacy-preserving inference entirely within the user's web browser—no backend server required.

![Fabric Defect Detection](https://img.shields.io/badge/Status-Active-success)
![TensorFlow Lite](https://img.shields.io/badge/AI-TensorFlow_Lite-orange)
![MediaPipe](https://img.shields.io/badge/Framework-MediaPipe-blue)

## 🌟 Key Features

*   **Real-Time Live Camera Detection:** Process live video feeds from a webcam or mobile camera at high frame rates.
*   **Static Image Uploads:** Analyze pre-captured images of fabrics for quality assurance checks.
*   **Two-Stage AI Pipeline:** 
    1.  **Object Detector:** Rapidly scans the image to identify regions of interest (potential defects).
    2.  **Image Classifier:** Crops the detected regions and performs a deep classification to determine the specific defect type.
*   **Temporal Confidence Smoothing:** Advanced tracking logic prevents "flickering" boxes and ensures stable, highly confident defect predictions across moving video frames.
*   **Audio Alerts (Accessibility):** Utilizes the native browser `SpeechSynthesis` API to announce detected defects hands-free.
*   **Zero Backend Required:** All AI processing runs via WebAssembly and WebGL in the browser.

## 🚀 How to Run the Application

Because this application relies on loading local AI models (`.tflite` files), it **cannot** be opened directly by double-clicking the `index.html` file (your browser will block the models due to CORS security policies). 

You must run a simple local web server.

### Prerequisites
You need either Python or Node.js installed on your computer.

### Option A: Using Python (Recommended)
1. Open your terminal or command prompt.
2. Navigate to the project folder:
   ```bash
   cd path/to/fabric-defect-detection-webapp-main
   ```
3. Start the built-in Python web server:
   ```bash
   python -m http.server 8000
   ```
4. Open your web browser and go to: `http://localhost:8000`

### Option B: Using Node.js (npx)
1. Open your terminal or command prompt.
2. Navigate to the project folder:
   ```bash
   cd path/to/fabric-defect-detection-webapp-main
   ```
3. Run the `http-server` package:
   ```bash
   npx http-server -p 8000
   ```
4. Open your web browser and go to: `http://localhost:8000`

## 🧠 Model Architecture & Future Scaling

The `app.js` file has been structurally prepared to handle advanced industrial AI architectures. If you wish to retrain your models for higher accuracy, the app currently supports:

*   **Model Ensembling:** The code is prepared to load a secondary classifier (`imageClassifierAlt`) to cross-reference predictions (e.g., pairing a MobileNet model with an EfficientNet model) and average confidence scores.
*   **Hierarchical Routing:** Includes a placeholder `determineFabricType()` function to dynamically route specific fabric textures (Denim, Silk, Cotton) to specialized defect classifiers.
*   **Hybrid Edge-Cloud Verification:** Contains an asynchronous `verifyWithCloud()` function designed to hand off uncertain edge predictions to a massive backend PyTorch server for deep analysis. 

*(For instructions on how to train models for these advanced features, please see the `training_guide.md` and `anomaly_architecture.md` files included in this repository).*

## 🛠 Tech Stack

*   **Frontend:** Vanilla HTML5, CSS3, JavaScript (ES6)
*   **AI Framework:** `@mediapipe/tasks-vision` (WebAssembly/GPU Delegate)
*   **Current Models:** 
    *   `detectorv3.tflite` / `detectorv4.tflite`
    *   `classifierv5.tflite`