# Anomaly Detection Transition Guide

Moving from a standard Object Detection/Classification pipeline (MediaPipe Tasks) to an **Anomaly Detection** pipeline is a significant architectural shift. This guide explains how to restructure your web app to support this "Perfect Reference" model approach.

## 1. The Core Difference
*   **Current Model (Supervised):** Looks for specific known shapes (Holes, Tears). Fails on unseen defects.
*   **Anomaly Model (Unsupervised):** Learns the pattern of a *perfect* piece of fabric. If the live camera feed deviates from that perfect pattern, it flags it as an anomaly.

## 2. Replacing MediaPipe with TensorFlow.js (tfjs)
MediaPipe Tasks Vision is highly optimized but rigid. It does not natively support complex custom anomaly models like PatchCore or custom Autoencoders. 

To implement Anomaly Detection, you must switch your inference engine in `app.js` to **TensorFlow.js**.

**Steps to Transition:**
1.  Remove the `@mediapipe/tasks-vision` import.
2.  Import TensorFlow.js via CDN: `<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@latest"></script>`
3.  Load your custom anomaly model:
    ```javascript
    const model = await tf.loadGraphModel('path/to/anomaly_model/model.json');
    ```

## 3. The New Inference Loop
Instead of getting bounding boxes, an anomaly model usually outputs an **Anomaly Map** (a heatmap indicating which pixels look "wrong").

```javascript
async function processVideoFrame() {
    // 1. Capture frame to tensor
    const imageTensor = tf.browser.fromPixels(videoElement);
    
    // 2. Preprocess (resize, normalize)
    const processedTensor = preprocess(imageTensor);
    
    // 3. Run Inference
    const anomalyMap = model.predict(processedTensor);
    
    // 4. Post-process (convert tensor back to image data)
    const anomalyScore = calculateMaxScore(anomalyMap);
    
    if (anomalyScore > THRESHOLD) {
        // Draw red overlay on the canvas where the anomaly map is hot
        drawHeatmapOverlay(canvasCtx, anomalyMap);
        speakDefect("Anomaly Detected");
    }
    
    // Cleanup memory (crucial in tfjs)
    imageTensor.dispose();
    processedTensor.dispose();
    anomalyMap.dispose();
    
    requestAnimationFrame(processVideoFrame);
}
```

## 4. Model Training (Backend)
You will train this model in Python using libraries like **Anomalib** (by OpenVINO) or **PyTorch**.
You only need a dataset of *good* fabric.
Once trained, export the model to ONNX, and then convert it to TensorFlow.js web format using the `tensorflowjs_converter` command-line tool.
