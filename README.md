# Real-Time Fall Detection System

A real-time computer vision system for detecting human falls from a webcam feed. The project uses **MediaPipe** to extract body pose landmarks and supports two machine-learning classifiers—**Support Vector Machine (SVM)** and a simple **PyTorch neural network**—to classify each detected pose as either **Normal** or **Fall down**.

The processed camera frames are sent to a **Flask** server and displayed in a browser through **Server-Sent Events (SSE)**, providing a lightweight real-time monitoring interface.

## Features

- Real-time webcam-based fall detection
- Human pose estimation using MediaPipe Holistic
- 33 pose landmarks with `x`, `y`, `z`, and visibility values
- 132-dimensional pose feature vector per frame
- Two classification approaches:
  - Support Vector Machine (SVM)
  - Fully connected PyTorch neural network
- Custom pose-data collection for model training
- Live camera frame streaming to a Flask web application
- Browser-based visualization using HTML Canvas and Server-Sent Events
- Timestamp and prediction label rendered directly on the video frame

## System Overview

```text
Webcam
  |
  v
OpenCV
  |
  v
MediaPipe Holistic
  |
  +--> 33 pose landmarks
  |      x 4 values each
  |      = 132 features
  |
  v
SVM / PyTorch Classifier
  |
  +--> Normal
  +--> Fall down
  |
  v
Annotated Camera Frame
  |
  v
Base64 + HTTP POST
  |
  v
Flask Server
  |
  v
Server-Sent Events (SSE)
  |
  v
Browser Camera View
```

## Project Structure

```text
fall-detection-system-main/
├── app.py
├── README.md
├── static/
│   ├── script_camera_stream.js
│   └── style.css
├── templates/
│   ├── camera_view.html
│   ├── footer.html
│   ├── header.html
│   └── index.html
└── OldManFalls/
    ├── Falling.mp4
    ├── MediapipeDataCollect.py
    ├── cameraStart.py
    ├── cameraStartSVM.py
    ├── cameraStartTorch.py
    ├── trainSVC.py
    └── trainTorch.py
```

### Main Files

| File | Description |
| --- | --- |
| `app.py` | Flask server that receives camera frames and streams the latest frame to the browser using SSE. |
| `OldManFalls/MediapipeDataCollect.py` | Captures MediaPipe pose landmarks from a webcam and stores them in CSV files for training. |
| `OldManFalls/trainSVC.py` | Trains an SVM classifier and saves it as `svm_model.pkl`. |
| `OldManFalls/trainTorch.py` | Trains a fully connected PyTorch classifier and saves its weights as `model.pth`. |
| `OldManFalls/cameraStart.py` | Streams raw webcam frames to the Flask server without fall classification. |
| `OldManFalls/cameraStartSVM.py` | Performs real-time SVM fall detection and sends annotated frames to the Flask server. |
| `OldManFalls/cameraStartTorch.py` | Performs real-time PyTorch fall detection and sends annotated frames to the Flask server. |
| `static/script_camera_stream.js` | Receives the SSE stream and renders Base64 camera frames on an HTML Canvas. |
| `templates/camera_view.html` | Browser interface for viewing the live camera stream. |

## How It Works

### 1. Pose Extraction

Each webcam frame is processed by MediaPipe Holistic. When a pose is detected, the system extracts 33 pose landmarks.

For each landmark, four values are used:

```text
x, y, z, visibility
```

This produces:

```text
33 landmarks × 4 values = 132 features
```

These 132 values are used as the input to the fall-detection classifier.

### 2. Classification

The project supports two model implementations.

#### SVM

`trainSVC.py` trains a Scikit-learn `SVC` model using two classes:

```text
0 -> Normal
1 -> Fall down
```

The trained model is saved as:

```text
svm_model.pkl
```

#### PyTorch Neural Network

`trainTorch.py` uses a simple feed-forward neural network:

```text
132 input features
        |
        v
64 neurons + ReLU
        |
        v
32 neurons + ReLU
        |
        v
2 output classes
```

The model weights are saved as:

```text
model.pth
```

### 3. Live Streaming

After classification, the camera client:

1. Draws the MediaPipe skeleton on the frame.
2. Adds the predicted state and current timestamp.
3. Encodes the frame as a Base64 JPEG image.
4. Sends it to Flask through `POST /post_camera_frame`.
5. Flask stores the most recent frame in memory.
6. The browser subscribes to `/get_camera_stream` using Server-Sent Events.
7. JavaScript renders each received frame on an HTML Canvas.

## Requirements

- Python 3
- Webcam
- Flask
- OpenCV
- MediaPipe
- NumPy
- Pandas
- Scikit-learn
- Joblib
- Requests
- PyTorch — only required for the PyTorch model

Install the Python dependencies with:

```bash
pip install flask opencv-python mediapipe numpy pandas scikit-learn joblib requests torch
```

> `MediapipeDataCollect.py` uses the Windows-only `winsound` module to play a short beep after collecting a sample. On macOS or Linux, remove or replace the `winsound` import and `winsound.Beep(...)` call.

## Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd fall-detection-system-main
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install flask opencv-python mediapipe numpy pandas scikit-learn joblib requests torch
```

## Quick Start

### Step 1 — Start the Flask server

From the project root:

```bash
python app.py
```

The server runs on:

```text
http://localhost:5000
```

Open the camera view at:

```text
http://localhost:5000/visualize-camera_view
```

### Step 2 — Configure the camera client

The current camera scripts contain a hard-coded Flask server address:

```python
http://10.40.60.82:5000/post_camera_frame
```

Change it to the address of the machine running `app.py`.

For local testing, use:

```python
http://127.0.0.1:5000/post_camera_frame
```

If the camera and Flask server run on different machines, use the Flask server's LAN IP address instead.

### Step 3 — Run a camera client

Move into the model directory:

```bash
cd OldManFalls
```

For raw camera streaming:

```bash
python cameraStart.py
```

For SVM fall detection:

```bash
python cameraStartSVM.py
```

For PyTorch fall detection:

```bash
python cameraStartTorch.py
```

Then open the camera-view page in your browser to see the live stream.

## Collecting Training Data

The model expects two classes stored in a `dataSet` directory:

```text
OldManFalls/
└── dataSet/
    ├── 0.csv    # Normal poses
    └── 1.csv    # Falling poses
```

Create the directory if it does not exist:

```bash
mkdir dataSet
```

In `MediapipeDataCollect.py`, set the output file:

```python
csv_filename = "./dataSet/0.csv"
```

Use `0.csv` to collect normal-pose samples and `1.csv` to collect fall samples.

Run the collector:

```bash
python MediapipeDataCollect.py
```

The script waits approximately five seconds before starting. After that, it stores a pose sample approximately every two seconds whenever MediaPipe successfully detects pose landmarks.

Press `q` in the OpenCV window to stop data collection.

> The current repository does not include the generated training CSV files, so you must collect or provide the dataset before training a new model.

## Training the Models

### Train the SVM model

From `OldManFalls/`:

```bash
python trainSVC.py
```

The script:

- Loads `dataSet/0.csv` and `dataSet/1.csv`
- Splits the data into 80% training and 20% testing sets
- Trains an `SVC` classifier
- Prints test accuracy
- Saves the trained classifier as `svm_model.pkl`

After training, run:

```bash
python cameraStartSVM.py
```

### Train the PyTorch model

From `OldManFalls/`:

```bash
python trainTorch.py
```

The script trains a neural network for 50 epochs and saves the model weights as:

```text
model.pth
```

After training, run:

```bash
python cameraStartTorch.py
```

> **Implementation note:** `trainTorch.py` standardizes the training features with `StandardScaler`, but the current inference script does not persist and reuse that scaler. For reliable PyTorch inference, save the fitted scaler during training and apply the same transformation in `cameraStartTorch.py` before prediction.

## Flask API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Displays the project home page. |
| `GET` | `/visualize-camera_view` | Displays the live camera monitoring page. |
| `POST` | `/post_camera_frame` | Receives a Base64-encoded camera frame and timestamp from the camera client. |
| `GET` | `/get_camera_stream` | Streams the latest camera frame to the browser using SSE. |

### Camera Frame Payload

The camera client sends JSON in the following format:

```json
{
  "image": "<base64-encoded-image>",
  "timestamp": "2026-01-01 12:00:00"
}
```

If the camera is unavailable, the client sends `"NC"` as the image value.

## Technologies Used

- **Python** — application and machine-learning logic
- **OpenCV** — webcam capture and frame annotation
- **MediaPipe** — real-time pose landmark detection
- **Scikit-learn** — SVM classifier
- **PyTorch** — neural-network classifier
- **Flask** — backend web server
- **Server-Sent Events (SSE)** — real-time server-to-browser streaming
- **HTML / CSS / JavaScript** — browser monitoring interface

