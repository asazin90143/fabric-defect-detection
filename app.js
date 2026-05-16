import { ObjectDetector, ImageClassifier, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3";

// Elements
const videoElement = document.getElementById('video');
const canvasElement = document.getElementById('canvas');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');

// Add these variables near the top of your file with the other let declarations
const fpsValEl = document.getElementById('fps-val');
const latencyValEl = document.getElementById('latency-val');
let frameCount = 0;
let lastFpsTime = performance.now();

// Add these to the top of app.js
let classificationThrottle = 0;
let temporalTracker = new Map(); // Store temporal history for boxes

let mediaStream = null;
let objectDetector = null;
let imageClassifier = null;
let imageClassifierAlt = null; // Phase 2: Ensembling placeholder

// ---------------------------
// VOICE SETTINGS
// ---------------------------

let voiceEnabled = false;
let speechUnlocked = false;

let lastSpokenLabel = null;
let lastSpokenTime = 0;

const SPEECH_COOLDOWN_MS = 2000;

// Create voice buttons dynamically
const controlsDiv = document.querySelector('.controls');

const voiceOnBtn = document.createElement('button');
voiceOnBtn.textContent = 'Voice ON';

const voiceOffBtn = document.createElement('button');
voiceOffBtn.textContent = 'Voice OFF';

controlsDiv.appendChild(voiceOnBtn);
controlsDiv.appendChild(voiceOffBtn);

// ---------------------------
// ENABLE VOICE
// ---------------------------

voiceOnBtn.addEventListener('click', () => {

    voiceEnabled = true;

    // IMPORTANT:
    // Mobile browsers require speech
    // to be triggered directly by user interaction
    const unlockUtterance = new SpeechSynthesisUtterance("Voice alerts enabled");

    unlockUtterance.volume = 1.0;
    unlockUtterance.rate = 1.0;
    unlockUtterance.pitch = 1.0;

    speechSynthesis.speak(unlockUtterance);

    speechUnlocked = true;

    console.log("Voice enabled");
});

voiceOffBtn.addEventListener('click', () => {

    voiceEnabled = false;

    speechSynthesis.cancel();

    console.log("Voice disabled");
});

// ---------------------------
// SPEAK FUNCTION
// ---------------------------

function speakDefect(label) {
    if (!voiceEnabled || !speechUnlocked) return;
    if (!label) return;

    const normalized = label.toLowerCase().replace(/\s+/g, '_');

    // Silent fallback labels
    if (normalized === 'defect_free') return;
    if (normalized === 'defect') return;

    const now = Date.now();

    if (
        normalized === lastSpokenLabel &&
        (now - lastSpokenTime) < SPEECH_COOLDOWN_MS
    ) {
        return;
    }

    speechSynthesis.cancel();

    const cleanLabel = label
        .replace(/_/g, ' ')
        .replace(/\b\w/g, c => c.toUpperCase());

    const utterance = new SpeechSynthesisUtterance(`${cleanLabel} detected`);
    utterance.volume = 1.0;
    utterance.rate = 1.0;
    utterance.pitch = 1.0;

    speechSynthesis.speak(utterance);

    lastSpokenLabel = normalized;
    lastSpokenTime = now;
}

// ---------------------------
// UI ROUTING & NAVIGATION
// ---------------------------

const viewLanding = document.getElementById('view-landing');
const viewLive = document.getElementById('view-live');
const viewUpload = document.getElementById('view-upload');

const navLiveBtn = document.getElementById('nav-live-btn');
const navUploadBtn = document.getElementById('nav-upload-btn');
const backLiveBtn = document.getElementById('back-live-btn');
const backUploadBtn = document.getElementById('back-upload-btn');

// Navigate to Live Camera
navLiveBtn.addEventListener('click', () => {
    viewLanding.classList.add('hidden');
    viewLive.classList.remove('hidden');
});

// Navigate to Image Upload
navUploadBtn.addEventListener('click', () => {
    viewLanding.classList.add('hidden');
    viewUpload.classList.remove('hidden');
});

// Go back from Live Camera
backLiveBtn.addEventListener('click', () => {
    // Ensure camera turns off when leaving the page
    if (!stopBtn.disabled) {
        stopCamera();
    }
    viewLive.classList.add('hidden');
    viewLanding.classList.remove('hidden');
});

// Go back from Image Upload
backUploadBtn.addEventListener('click', () => {
    viewUpload.classList.add('hidden');
    viewLanding.classList.remove('hidden');
});

// ---------------------------
// INITIALIZE MEDIAPIPE
// ---------------------------

async function initializeMediaPipe() {

    try {

        const vision = await FilesetResolver.forVisionTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
        );

        objectDetector = await ObjectDetector.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: 'detectorv3.tflite',
                delegate: 'GPU'
            },
            runningMode: 'VIDEO',
            maxResults: 20,
            scoreThreshold: 0.2
        });

        imageClassifier = await ImageClassifier.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: 'classifierv5.tflite',
                delegate: 'GPU'
            },
            runningMode: 'IMAGE',
            maxResults: 3,
            scoreThreshold: 0.2
        });

        // --- PHASE 2: ENSEMBLING PLACEHOLDER ---
        imageClassifierAlt = await ImageClassifier.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: 'classifierv5.tflite', // Swap with new model later
                delegate: 'GPU'
            },
            runningMode: 'IMAGE',
            maxResults: 3,
            scoreThreshold: 0.2
        });

        console.log('Models loaded successfully');

    } catch (error) {

        console.error('Model loading error:', error);

        alert('Failed to load AI models.');

    }
}

// ---------------------------
// CAMERA
// ---------------------------

async function startCamera() {

    try {

        const constraints = {
            video: {
                facingMode: { ideal: 'environment' },
                width: { ideal: 1280 },
                height: { ideal: 720 }
            },
            audio: false
        };

        mediaStream = await navigator.mediaDevices.getUserMedia(constraints);

        videoElement.srcObject = mediaStream;

        videoElement.onloadedmetadata = () => {

            videoElement.play();

            initializeCanvas();

            startProcessing();
        };

        startBtn.disabled = true;
        stopBtn.disabled = false;

        console.log("Camera started");

    } catch (error) {

        console.error("Camera error:", error);

        alert("Unable to access camera.");
    }
}

function stopCamera() {

    stopProcessing();

    if (mediaStream) {

        mediaStream.getTracks().forEach(track => track.stop());

        videoElement.srcObject = null;

        mediaStream = null;
    }

    speechSynthesis.cancel();

    startBtn.disabled = false;
    stopBtn.disabled = true;

    console.log("Camera stopped");
}

// ---------------------------
// CANVAS
// ---------------------------

function initializeCanvas() {

    canvasElement.width = videoElement.videoWidth;
    canvasElement.height = videoElement.videoHeight;
}

const ctx = canvasElement.getContext('2d');

const offscreenCanvas = document.createElement('canvas');

const offscreenCtx = offscreenCanvas.getContext('2d');

let animationFrameId = null;

// ---------------------------
// HIERARCHICAL ROUTING
// ---------------------------

function determineFabricType(canvas) {
    // Placeholder for Phase 2 Hierarchical Routing.
    // In the future, run a small model here to return "Denim", "Cotton", etc.
    return "General"; 
}

// ---------------------------
// HYBRID EDGE-CLOUD VERIFICATION
// ---------------------------
async function verifyWithCloud(canvas, boxKey, currentLabel, currentConfidence) {
    try {
        const imageData = canvas.toDataURL('image/jpeg', 0.8);
        
        // Placeholder URL for the Python Backend (Phase 3)
        // const response = await fetch('http://localhost:8000/verify', {
        //     method: 'POST',
        //     headers: { 'Content-Type': 'application/json' },
        //     body: JSON.stringify({ image: imageData, label: currentLabel })
        // });
        // if (response.ok) {
        //     return await response.json(); // e.g., { verifiedLabel: "Hole", verifiedConfidence: 0.99 }
        // }
        
        // Mock response so it doesn't break while server is unbuilt
        return null; 
    } catch (error) {
        console.warn("Cloud verification failed, falling back to Edge.", error);
        return null;
    }
}

// ---------------------------
// MAIN PROCESSING LOOP
// ---------------------------

function processVideoFrame(timestamp) {
    ctx.clearRect(0, 0, canvasElement.width, canvasElement.height);

    if (videoElement.readyState !== videoElement.HAVE_ENOUGH_DATA) {
        animationFrameId = requestAnimationFrame(processVideoFrame);
        return;
    }

    const frameStartTime = performance.now(); // Start timer

    // --- OPTIMIZATION 3 SETUP: Frame Skipping ---
    classificationThrottle++;
    const shouldClassify = classificationThrottle % 2 === 0; // Classify every 2nd frame

    // Prune old tracked labels periodically to prevent memory leaks
    if (frameCount % 60 === 0) {
        for (const [key, value] of temporalTracker.entries()) {
            if (frameCount - value.lastSeen > 30) {
                temporalTracker.delete(key);
            }
        }
    }

    try {
        const detections = objectDetector.detectForVideo(videoElement, timestamp);
        let bestLabel = null;
        let bestConfidence = 0;

        if (detections.detections && detections.detections.length > 0) {

            // --- OPTIMIZATION 2: Limit Classifications ---
            // Sort by the detector's confidence score and only keep the top 2 detections
            const topDetections = detections.detections
                .sort((a, b) => b.categories[0].score - a.categories[0].score)
                .slice(0, 5);

            for (const detection of topDetections) {
                const bbox = detection.boundingBox;
                const startX = bbox.originX;
                const startY = bbox.originY;
                const width = bbox.width;
                const height = bbox.height;

                // Create a spatial key based on approximate coordinates (rounded to nearest 20px)
                // This lets us recognize the same bounding box across multiple frames
                const boxKey = `${Math.round(startX / 20)}_${Math.round(startY / 20)}`;

                let label = null; // Fallback label
                let confidence = detection.categories[0].score; // Detector confidence

                // --- OPTIMIZATION 3 EXECUTION: Conditional Classification & Temporal Smoothing ---
                if (shouldClassify) {
                    offscreenCanvas.width = width;
                    offscreenCanvas.height = height;
                    offscreenCtx.filter = 'contrast(120%) brightness(110%)';
                    offscreenCtx.drawImage(videoElement, startX, startY, width, height, 0, 0, width, height);

                    // --- HIERARCHICAL ROUTING LOGIC ---
                    const fabricType = determineFabricType(offscreenCanvas);
                    let activeClassifier = imageClassifier;
                    
                    // In the future, route to specialized models:
                    // if (fabricType === 'Denim') activeClassifier = denimClassifier;

                    const classification = activeClassifier.classify(offscreenCanvas);
                    const classificationAlt = imageClassifierAlt ? imageClassifierAlt.classify(offscreenCanvas) : null;

                    if (classification.classifications && classification.classifications.length > 0) {
                        const categories = classification.classifications[0].categories;
                        if (categories.length > 0) {
                            const topCategory = categories[0];
                            label = topCategory.categoryName;
                            confidence = topCategory.score;

                            // --- ENSEMBLING LOGIC ---
                            if (classificationAlt && classificationAlt.classifications && classificationAlt.classifications.length > 0) {
                                const altCategories = classificationAlt.classifications[0].categories;
                                if (altCategories.length > 0) {
                                    const altTop = altCategories[0];
                                    if (altTop.categoryName === label) {
                                        confidence = (confidence + altTop.score) / 2; // Average confidence
                                    } else if (altTop.score > confidence) {
                                        label = altTop.categoryName; // Override if alt is more confident
                                        confidence = altTop.score;
                                    }
                                }
                            }

                            // Update Temporal Tracker
                            let history = temporalTracker.get(boxKey) || { label: label, confidence: confidence, count: 0, lastSeen: frameCount };
                            if (history.label === label) {
                                history.count += 1;
                                // Boost confidence if seen consecutively (up to max 1.0)
                                history.confidence = Math.min(1.0, history.confidence + (0.05 * history.count));
                            } else {
                                // Reset tracker if label changed
                                history = { label: label, confidence: confidence, count: 1, lastSeen: frameCount };
                            }
                            history.lastSeen = frameCount;
                            temporalTracker.set(boxKey, history);

                            label = history.label;
                            confidence = history.confidence;

                            // --- HYBRID EDGE-CLOUD LOGIC ---
                            // If the model is uncertain, ask the cloud (async, non-blocking)
                            if (confidence > 0.4 && confidence < 0.75) {
                                verifyWithCloud(offscreenCanvas, boxKey, label, confidence).then(cloudResult => {
                                    if (cloudResult) {
                                        // Force update the tracker with the cloud's highly accurate result
                                        let h = temporalTracker.get(boxKey);
                                        if (h) {
                                            h.label = cloudResult.verifiedLabel;
                                            h.confidence = Math.max(0.9, cloudResult.verifiedConfidence); // Lock it high
                                            temporalTracker.set(boxKey, h);
                                        }
                                    }
                                });
                            }
                        }
                    }
                } else {
                    // Use temporally smoothed result from previous frames
                    const tracked = temporalTracker.get(boxKey);
                    if (tracked && (frameCount - tracked.lastSeen < 15)) {
                        label = tracked.label;
                        confidence = tracked.confidence;
                    }
                }

                // Normal drawing and voice logic below
                if (!label) {
                    continue;
                }

                const normalized = label.toLowerCase().replace(/\s+/g, '_');

                if (normalized !== 'defect_free' && normalized !== 'defect') {
                    if (confidence > bestConfidence) {
                        bestConfidence = confidence;
                        bestLabel = label;
                    }

                    let boxColor = '#ff0000';
                    if (confidence >= 0.8) boxColor = '#00ff00';
                    else if (confidence >= 0.5) boxColor = '#ffa500';

                    ctx.strokeStyle = boxColor;
                    ctx.lineWidth = 3;
                    ctx.strokeRect(startX, startY, width, height);

                    const labelText = `${label} (${(confidence * 100).toFixed(1)}%)`;
                    ctx.font = 'bold 16px Arial';
                    const textWidth = ctx.measureText(labelText).width;

                    ctx.fillStyle = boxColor;
                    ctx.fillRect(startX, startY - 30, textWidth + 10, 28);
                    ctx.fillStyle = '#000000';
                    ctx.fillText(labelText, startX + 5, startY - 10);
                }
            }

            if (bestLabel && bestConfidence >= 0.5) {
                speakDefect(bestLabel);
            }

        } else {
            ctx.font = 'bold 24px Arial';
            ctx.fillStyle = '#00ff00';
            ctx.fillText('No defects detected', 20, 40);
        }

    } catch (error) {
        console.error('Frame processing error:', error);
    }

    // --- LATENCY & FPS CALCULATION ---
    const frameEndTime = performance.now();
    const latency = frameEndTime - frameStartTime;
    latencyValEl.textContent = latency.toFixed(1);

    frameCount++;
    if (frameEndTime - lastFpsTime >= 1000) { // Update FPS every 1 second
        fpsValEl.textContent = frameCount;
        frameCount = 0;
        lastFpsTime = frameEndTime;
    }

    animationFrameId = requestAnimationFrame(processVideoFrame);
}

// ---------------------------
// START/STOP PROCESSING
// ---------------------------

function startProcessing() {

    if (!animationFrameId) {

        animationFrameId =
            requestAnimationFrame(processVideoFrame);
    }
}

function stopProcessing() {

    if (animationFrameId) {

        cancelAnimationFrame(animationFrameId);

        animationFrameId = null;
    }

    ctx.clearRect(
        0,
        0,
        canvasElement.width,
        canvasElement.height
    );
}

// ---------------------------
// BUTTON EVENTS
// ---------------------------

startBtn.addEventListener('click', startCamera);

stopBtn.addEventListener('click', stopCamera);

stopBtn.disabled = true;

// ---------------------------
// INIT
// ---------------------------

initializeMediaPipe();


// ---------------------------
// STATIC IMAGE UPLOAD PROCESSING
// ---------------------------

const imageInput = document.getElementById('imageInput');
const uploadResultContainer = document.getElementById('upload-result-container');
const uploadedImage = document.getElementById('uploaded-image');
const uploadCanvas = document.getElementById('upload-canvas');
const uploadCtx = uploadCanvas.getContext('2d');

// Load selected image
imageInput.addEventListener('change', (event) => {
    const file = event.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (e) => {
        uploadedImage.src = e.target.result;
        uploadResultContainer.classList.remove('hidden');
    };
    reader.readAsDataURL(file);
});

// Once image renders, process it
uploadedImage.addEventListener('load', () => {
    // Match canvas internal resolution to the actual image pixels
    uploadCanvas.width = uploadedImage.naturalWidth;
    uploadCanvas.height = uploadedImage.naturalHeight;
    processStaticImage();
});

function processStaticImage() {
    if (!objectDetector || !imageClassifier) {
        alert("AI Models are still loading, please wait a moment...");
        return;
    }

    uploadCtx.clearRect(0, 0, uploadCanvas.width, uploadCanvas.height);

    try {
        // We use detectForVideo with a mock timestamp because the model was initialized in VIDEO mode
        const detections = objectDetector.detectForVideo(uploadedImage, performance.now());

        if (detections.detections && detections.detections.length > 0) {
            for (const detection of detections.detections) {
                const bbox = detection.boundingBox;
                const startX = bbox.originX;
                const startY = bbox.originY;
                const width = bbox.width;
                const height = bbox.height;

                // Crop for classification
                offscreenCanvas.width = width;
                offscreenCanvas.height = height;
                offscreenCtx.filter = 'contrast(120%) brightness(110%)';
                offscreenCtx.drawImage(uploadedImage, startX, startY, width, height, 0, 0, width, height);

                const classification = imageClassifier.classify(offscreenCanvas);

                if (classification.classifications && classification.classifications.length > 0) {
                    const categories = classification.classifications[0].categories;
                    if (categories.length > 0) {
                        const topCategory = categories[0];
                        const label = topCategory.categoryName;
                        if (label.toLowerCase().replace(/\s+/g, '_') === 'defect') {
                            continue;
                        }
                        const confidence = topCategory.score;
                        const normalized = label.toLowerCase().replace(/\s+/g, '_');

                        if (normalized !== 'defect_free') {
                            let boxColor = '#ff0000';
                            if (confidence >= 0.8) boxColor = '#00ff00';
                            else if (confidence >= 0.5) boxColor = '#ffa500';

                            // Scale drawing elements based on image resolution
                            const scaleFactor = Math.max(1, uploadCanvas.width / 800);

                            // Draw box
                            uploadCtx.strokeStyle = boxColor;
                            uploadCtx.lineWidth = 4 * scaleFactor;
                            uploadCtx.strokeRect(startX, startY, width, height);

                            // Draw Label
                            const labelText = `${label} (${(confidence * 100).toFixed(1)}%)`;
                            uploadCtx.font = `bold ${18 * scaleFactor}px Arial`;
                            const textWidth = uploadCtx.measureText(labelText).width;

                            uploadCtx.fillStyle = boxColor;
                            uploadCtx.fillRect(startX, startY - (30 * scaleFactor), textWidth + (15 * scaleFactor), (30 * scaleFactor));

                            uploadCtx.fillStyle = '#000000';
                            uploadCtx.fillText(labelText, startX + (5 * scaleFactor), startY - (8 * scaleFactor));
                        }
                    }
                }
            }
        } else {
            // Draw "No defects" text
            const scaleFactor = Math.max(1, uploadCanvas.width / 800);
            uploadCtx.font = `bold ${24 * scaleFactor}px Arial`;
            uploadCtx.fillStyle = '#00ff00';
            uploadCtx.fillText('No defects detected', 20 * scaleFactor, 40 * scaleFactor);
        }
    } catch (error) {
        console.error('Image processing error:', error);
        alert("Error analyzing image.");
    }
}