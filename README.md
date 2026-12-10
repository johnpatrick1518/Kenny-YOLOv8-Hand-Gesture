# Kenny YOLOv8 Hand Gesture Recognition

### Real-Time Hand Gesture Recognition Using Computer Vision and Deep Learning

A computer vision project that explores hand gesture recognition using **YOLOv8, MediaPipe, OpenCV, and Python**. The project includes model training resources, gesture-related datasets, validation data, webcam benchmarking resources, and a web application.

The goal is to develop a system that can recognize hand gestures from visual input and provide a foundation for real-time, camera-based interaction.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-purple" alt="YOLOv8">
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/MediaPipe-Hand%20Landmarks-orange" alt="MediaPipe">
  <img src="https://img.shields.io/badge/Flask-Web%20Application-black?logo=flask" alt="Flask">
  <img src="https://img.shields.io/badge/Status-In%20Development-yellow" alt="Project Status">
</p>

---

## Table of Contents

- [Overview](#-overview)
- [Project Objectives](#-project-objectives)
- [Key Features](#-key-features)
- [Technologies Used](#-technologies-used)
- [How It Works](#-how-it-works)
- [Project Structure](#-project-structure)
- [Requirements](#-requirements)
- [Installation](#-installation)
- [Running the Project](#-running-the-project)
- [Dataset Organization](#-dataset-organization)
- [Model Training and Evaluation](#-model-training-and-evaluation)
- [Web Application](#-web-application)
- [Performance Evaluation](#-performance-evaluation)
- [Troubleshooting](#-troubleshooting)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)
- [Learning Outcomes](#-learning-outcomes)
---

## Overview

### Implemented application: ThumbScan

The current Flask entrypoint, `webapp/app.py`, implements a two-stage thumbs-up recognition pipeline. A hand detector localizes hands and provides rough gesture information; a YOLOv8 classifier rechecks padded crops. Non-thumbs-up detector labels can suppress classifier false positives. The default classification confidence is 0.80. The deployed label is Thumbs Up; this is not the three-class Kenny Gesture Lab application.

| Environment variable | Default checkpoint |
|---|---|
| YOLO_CLASSIFIER | models/thumbs_up_classifier.pt |
| YOLO_TEACHER | models/teacher_haGRID_yolo26n.pt |
| YOLO_MODEL | models/thumbs_up_best.pt |

The application includes alternative checkpoint paths. Use trusted weights and verify the selected model before evaluation.

```mermaid
flowchart LR
 A[Camera or image] --> B[Hand detector]
 B --> C[Padded hand crops]
 C --> D[YOLOv8 classifier]
 D --> E[Confidence and gesture filtering]
 E --> F[Thumbs-up result]
```

Run from the repository root after installing dependencies: `python webapp/app.py`. The supplied Bash launcher specifically expects `.venv/bin/python` and suggests Python 3.12; it invokes the same entrypoint. Check the actual terminal URL. No fresh accuracy or latency measurements are claimed.

[Author portfolio](https://johnpatrick1518-chi.vercel.app)


Hand gestures are a natural way for people to interact with computers without relying entirely on a keyboard, mouse, or touchscreen. Through computer vision, a camera can capture hand movements and allow a machine-learning model to identify visual patterns associated with different gestures.

**Kenny YOLOv8 Hand Gesture Recognition** is a project focused on exploring this approach using modern computer vision tools.

The project uses the Ultralytics YOLOv8 framework alongside MediaPipe and OpenCV to support hand-related visual processing and gesture recognition experiments. It also includes resources for training, validation, webcam benchmarking, and a Flask-based web application.

The repository is organized into separate directories to keep datasets, models, training resources, and application components manageable.

### Why This Project?

Traditional computer interaction depends on physical input devices. Hand gesture recognition provides another possible way to communicate with a computer, especially in applications involving touchless interaction.

This project explores how computer vision and deep learning can be used to:

- Analyze hand-related visual information.
- Recognize trained gesture classes.
- Process camera input for potential real-time interaction.
- Evaluate model behavior using validation datasets.
- Explore a web-based interface for gesture recognition.
- Investigate the practical performance of a camera-based recognition system.

The project can serve as a foundation for future applications involving touchless controls, interactive systems, and gesture-based interfaces.

---

## Project Objectives

The main objective is to develop and evaluate a hand gesture recognition system using YOLOv8 and related computer vision technologies.

Specific objectives include:

1. **Develop a gesture recognition pipeline** using Python and computer vision libraries.
2. **Explore deep-learning-based recognition** using the Ultralytics YOLOv8 framework.
3. **Process visual input** using OpenCV and, where appropriate, MediaPipe.
4. **Organize training and validation datasets** for structured experimentation.
5. **Evaluate model performance** using validation samples and webcam-based testing.
6. **Integrate recognition functionality into a web application** using Flask.
7. **Identify areas for improvement** in recognition accuracy, processing speed, and robustness under different conditions.

---

## Key Features

### Deep Learning with YOLOv8

Uses the Ultralytics YOLO framework for computer vision experiments involving hand gesture recognition.

YOLO models can identify visual patterns and predict classes and locations, depending on the task and model configuration.

### Hand-Related Visual Processing

Includes MediaPipe and OpenCV dependencies for hand-related visual processing.

MediaPipe can provide hand landmarks, while OpenCV supports image processing and camera input. The exact processing method depends on how these components are used in the application.

### 📷 Webcam Testing

The repository includes a `dataset_webcam_bench` directory for organizing webcam benchmarking resources.

This supports experimentation with camera-based input and helps provide a basis for evaluating the system under practical conditions.

### Organized Datasets

Separate dataset directories help distinguish cleaned classification data, validation images, and webcam benchmarking resources.

This organization supports more structured model development and testing.

### Web Application

The repository contains a `webapp` directory and Flask dependency, providing the foundation for a web-based interface.

The interface can serve as a way to access recognition functionality without requiring users to interact directly with every underlying Python component.

### 🔬 Training and Validation Resources

The `training` and `models` directories separate model-development resources from model files.

This makes the repository easier to maintain as training experiments and evaluation procedures evolve.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Ultralytics YOLOv8 | Deep-learning-based computer vision |
| PyTorch | Deep-learning framework used by the model ecosystem |
| MediaPipe | Hand landmark and visual processing capabilities |
| OpenCV | Image processing and camera input |
| Flask | Web application framework |
| NumPy | Numerical operations and array processing |
| Pillow | Image loading and manipulation |
| Matplotlib | Visualization and plotting |
| Git and GitHub | Version control and project hosting |

### Technology References

- [Python](https://www.python.org/)
- [Ultralytics YOLO](https://docs.ultralytics.com/)
- [PyTorch](https://pytorch.org/)
- [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide)
- [OpenCV](https://opencv.org/)
- [Flask](https://flask.palletsprojects.com/)
- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/)

---

## ⚙️ How It Works

The general workflow of a hand gesture recognition system consists of several stages.

### 1. Input Acquisition

The system receives visual input from a camera or an image source.

For webcam-based recognition, the input consists of successive video frames captured by the camera.

### 2. Image Processing

The input is prepared for analysis.

Depending on the implementation, this stage may involve resizing frames, converting color formats, or preparing images for inference.

OpenCV can be used for these image-processing operations.

### 3. Hand or Gesture Recognition

The processed visual input is passed to the recognition components.

YOLOv8 can perform inference using a trained model, while MediaPipe can provide hand landmark information if the application uses its hand-tracking functionality.

These tools serve different purposes and should not be assumed to operate in the same way.

### 4. Prediction Processing

The system interprets the model output according to the configured task.

For a trained classification or detection model, this may involve identifying the predicted class and examining its confidence score.

The available gesture classes depend on the model and dataset used.

### 5. Output Presentation

The recognition result can be presented through a visual interface or web application, depending on the implemented features.

### General Workflow

```text
         Camera or Image Input
                  |
                  v
          Image Preprocessing
                  |
                  v
       YOLOv8 / Hand Processing
                  |
                  v
        Gesture Prediction
                  |
                  v
        Result Interpretation
                  |
                  v
       Display or Web Interface
```

*Note: This diagram represents the general recognition workflow. It does not imply that every component is connected in precisely this order in the current implementation.*

---

## Project Structure

The repository is organized into the following main directories:

```text
Kenny-YOLOv8-Hand-Gesture/
│
├── dataset_cls_clean/
│   └── Cleaned classification dataset resources
│
├── dataset_teacher_photo_val/
│   └── Teacher-photo validation dataset
│
├── dataset_teacher_sil_val/
│   └── Teacher-silhouette validation dataset
│
├── dataset_webcam_bench/
│   └── Webcam benchmarking resources
│
├── models/
│   └── Model files and related resources
│
├── training/
│   └── Training scripts, configurations,
│       and experiment resources
│
├── webapp/
│   └── Web application components
│
├── .gitignore
│   └── Git exclusion rules
│
├── requirements.txt
│   └── Python dependencies
│
├── run_webapp.sh
│   └── Web application launch script
│
└── README.md
    └── Project documentation
```

The descriptions above explain the apparent purpose of each directory based on its name. Refer to the files inside each directory for the exact implementation details.

### Directory Descriptions

**`dataset_cls_clean/`**

Contains resources associated with a cleaned classification dataset. A properly prepared classification dataset should have consistent class labels and an organization that matches the model's training pipeline.

**`dataset_teacher_photo_val/`**

Contains resources associated with validation using teacher photographs. It can be used to investigate model behavior on that particular set of images.

**`dataset_teacher_sil_val/`**

Contains resources associated with validation using teacher silhouettes. It can support experiments involving differences in visual appearance and image representation.

**`dataset_webcam_bench/`**

Contains webcam benchmarking resources. It can support tests involving camera input and practical recognition conditions.

**`models/`**

Stores model-related resources. Depending on the implementation, this directory may contain trained weights, model configurations, or other files needed for inference.

**`training/`**

Contains resources related to model training and experimentation.

**`webapp/`**

Contains the web application components. Inspect this directory to identify the actual application entry point and how inference is connected to the interface.

**`requirements.txt`**

Lists the Python packages required by the project.

**`run_webapp.sh`**

Provides a shell script for launching the web application. Its exact behavior depends on the commands defined inside the script.

---

## Requirements

Before installing the project, prepare the following:

- Python environment compatible with the project's dependencies.
- pip package installer.
- Git.
- A webcam for live camera testing, if supported by the application.
- Internet access for installing dependencies and obtaining any model files that are not included in the repository.

The current dependency list includes:

```text
torch>=2.2
torchvision>=0.17
ultralytics>=8.4
mediapipe>=0.10
flask>=3.0
opencv-python>=4.8
numpy>=1.26
pillow>=10.0
matplotlib>=3.8
```

The repository also specifies the PyTorch CPU package index in `requirements.txt`.

For the most reliable installation, use the repository's actual `requirements.txt` rather than installing a separate set of package versions manually.

---

## Installation

### Step 1: Clone the Repository

Open a terminal or Command Prompt and run:

```bash
git clone https://github.com/johnpatrick1518/Kenny-YOLOv8-Hand-Gesture.git
```

Move into the project directory:

```bash
cd Kenny-YOLOv8-Hand-Gesture
```

### Step 2: Create a Virtual Environment

Creating a virtual environment helps keep project dependencies separate from other Python projects.

**Windows:**

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\activate
```

**Linux or macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

After activation, your terminal should indicate that the virtual environment is active.

### Step 3: Upgrade pip

Run:

```bash
python -m pip install --upgrade pip
```

### Step 4: Install the Dependencies

Install the packages listed in the repository:

```bash
python -m pip install -r requirements.txt
```

This installs the dependencies declared in the requirements file.

Installation time depends on your internet connection, operating system, Python environment, and available storage.

### Step 5: Verify the Installation

Check the Python version:

```bash
python --version
```

Check whether the main libraries are available:

```bash
python -c "import torch, cv2, ultralytics, mediapipe, flask; print('Core dependencies imported successfully')"
```

If the command completes successfully, those libraries are importable in the active environment.

---

## Running the Project

The repository includes a shell script named `run_webapp.sh`, suggesting that a launch procedure is provided for the web application.

### Option 1: Launch Using the Provided Script

On Linux or macOS, from the repository root, try:

```bash
chmod +x run_webapp.sh
./run_webapp.sh
```

Alternatively:

```bash
bash run_webapp.sh
```

Read the script before running it to understand which commands it executes.

### Option 2: Run on Windows

If you are using Windows, open `run_webapp.sh` in a text editor and inspect its commands.

You may be able to run it through Git Bash or another compatible shell.

If the script relies on Linux-specific commands, you may need to adapt the launch procedure for Windows.

Do not assume that a Python file inside `webapp/` can be launched directly until you have identified the application's entry point.

### Accessing the Web Application

After the application starts, check the terminal output for its local address.

If Flask is configured to run locally, the address may resemble:

```text
http://127.0.0.1:5000
```

This is only an example. Use the actual host and port printed by your application.

If the page does not open, check the terminal for errors and confirm that the required model files are available.

---

## Dataset Organization

The repository separates several types of dataset resources.

| Directory | Apparent Purpose |
|---|---|
| `dataset_cls_clean/` | Cleaned classification dataset |
| `dataset_teacher_photo_val/` | Validation using teacher photographs |
| `dataset_teacher_sil_val/` | Validation using teacher silhouettes |
| `dataset_webcam_bench/` | Webcam benchmarking resources |

### Why Dataset Organization Matters

A well-organized dataset makes it easier to prepare training samples, evaluate model performance, and reproduce experiments.

It also helps separate data used to train a model from data used to evaluate it.

### Classification Data

Classification datasets associate samples with their corresponding classes.

The exact folder structure must match the data-loading method used by the training code.

For example, a common image-classification layout is:

```text
dataset/
├── train/
│   ├── class_1/
│   └── class_2/
│
├── val/
│   ├── class_1/
│   └── class_2/
│
└── test/
    ├── class_1/
    └── class_2/
```

This is an illustrative example, not a claim about the current repository's internal dataset structure.

### Validation Data

Validation datasets can help evaluate how a model behaves on samples that were not used directly for fitting its parameters.

Using different image sources can also help reveal weaknesses associated with changes in lighting, image quality, background, or visual appearance.

### Webcam Benchmarking

Webcam tests can help investigate how a model performs on live camera input.

Useful observations include:

- Whether gestures are recognized consistently.
- How lighting affects predictions.
- How different camera distances affect recognition.
- Whether predictions fluctuate between classes.
- How responsive the application feels during live use.

The existence of a benchmarking directory does not, by itself, establish any particular measured performance result.

---

## Model Training and Evaluation

The project includes a `training/` directory for training-related resources and a `models/` directory for model files.

The precise training commands depend on the scripts and configurations contained in those directories.

### Typical Training Workflow

A machine-learning workflow for this type of project usually involves the following steps:

1. Prepare and inspect the dataset.
2. Verify that class labels and file organization are correct.
3. Select the appropriate model architecture.
4. Configure the training parameters.
5. Train or fine-tune the model.
6. Evaluate it using validation data.
7. Save the resulting model weights.
8. Test the model using separate images or webcam input.

### YOLOv8 Training Example

For a YOLO object-detection dataset, the general Ultralytics command is:

```bash
yolo detect train model=yolov8n.pt data=path/to/data.yaml epochs=50 imgsz=640
```

This is a generic example only. It should not be used unchanged unless your dataset is formatted for YOLO object detection and the required configuration file exists.

A classification model uses a different task configuration. Confirm whether the project's actual training pipeline uses classification, object detection, or another task before running a training command.

### Evaluation

Evaluation should use data that was not used to train the model.

Depending on the model task, useful metrics may include:

- **Accuracy:** The proportion of predictions that are correct in a classification task.
- **Precision:** The proportion of positive predictions that are correct.
- **Recall:** The proportion of relevant positive samples that are identified.
- **F1-score:** A combined measure of precision and recall.
- **Inference time:** The time required to process an input.
- **FPS:** The number of frames processed per second.
- **mAP:** A common evaluation metric for object-detection models.

Not every metric applies to every task. For example, mAP is commonly used for object detection, while accuracy and F1-score are commonly used for classification.

Actual results should be reported only after running the relevant evaluation procedure.

---

## Web Application

The repository contains a `webapp/` directory and a `run_webapp.sh` launch script.

Flask is included in the project's dependencies, indicating that the repository has components intended for a Python web application.

A web interface can provide a more accessible way to interact with a computer vision model.

Depending on the implemented features, a gesture recognition web application may provide:

- An interface for accessing the recognition system.
- A way to supply visual input.
- A display for recognition results.
- Integration with model inference.
- A user-facing interface for testing the system.

These are possible interface functions, not a guarantee that every feature is already implemented.

### Web Application Architecture

A typical architecture for this kind of system is:

```text
             User
              |
              v
       Web Application
              |
              v
        Flask Backend
              |
              v
      Computer Vision Model
              |
              v
       Prediction Results
              |
              v
       User Interface
```

Inspect the existing web application code to determine the actual request flow, inference mechanism, and interface components.

---

## Performance Evaluation

Evaluating the project under different conditions is important for understanding its strengths and limitations.

### Suggested Evaluation Areas

| Evaluation Area | What to Examine |
|---|---|
| Recognition quality | Whether the predicted gesture matches the actual gesture |
| Class performance | Whether some gesture classes are harder to recognize |
| Lighting conditions | Whether image brightness affects predictions |
| Background variation | Whether cluttered backgrounds reduce recognition quality |
| Camera distance | Whether gestures remain recognizable at different distances |
| Processing speed | How quickly the model processes input |
| Prediction stability | Whether predictions remain consistent across consecutive frames |
| Web application behavior | Whether inference and result presentation work correctly |

### Reporting Results

When reporting experimental results, include the model configuration, evaluation dataset, and relevant metrics.

A results table can be completed after testing:

| Metric | Result |
|---|---|
| Model used | To be documented |
| Number of evaluated samples | To be measured |
| Classification accuracy | To be measured, if applicable |
| Precision | To be measured, if applicable |
| Recall | To be measured, if applicable |
| F1-score | To be measured, if applicable |
| Average inference time | To be measured |
| Average FPS | To be measured during video testing |

Do not treat example values from other projects as results for this repository.

---

## Troubleshooting

### 1. Module Not Found

**Problem:** Python reports that a package cannot be imported.

**Possible solution:**

Activate the project's virtual environment and reinstall the dependencies:

```bash
python -m pip install -r requirements.txt
```

Confirm that the Python interpreter used to launch the application belongs to the same environment.

### 2. PyTorch Installation Problems

**Problem:** PyTorch fails to install or cannot access the expected compute device.

**Possible solution:**

Review the PyTorch installation instructions and choose a build compatible with your operating system and hardware.

The repository's requirements file specifies the CPU package index. Do not assume that CUDA or another GPU backend is configured.

### 3. Model File Not Found

**Problem:** The application cannot load its trained model.

**Possible solution:**

- Inspect the `models/` directory.
- Check the model path in the application code.
- Confirm that the expected weights file exists.
- Check whether the project requires a separate model download.

Use the actual filename and location configured by the application.

### 4. Webcam Cannot Be Opened

**Problem:** The application cannot access the camera.

**Possible solution:**

- Close other applications that may be using the webcam.
- Check your operating system's camera permissions.
- Confirm that the correct camera device is selected.
- Verify that OpenCV can access the camera independently.

A basic camera-access test is:

```python
import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open the camera.")
else:
    print("Camera opened successfully.")

cap.release()
```

Save this as a separate test file and run it from the project's active Python environment.

### 5. Web Application Does Not Start

**Problem:** The launch script fails or the application does not open.

**Possible solution:**

- Check that all dependencies are installed.
- Read `run_webapp.sh` to identify the command it executes.
- Review the terminal output for the first error.
- Verify the working directory and model paths.
- Confirm that the configured port is not already in use.

### 6. Predictions Are Inconsistent

**Problem:** The system recognizes a gesture inconsistently.

**Possible solution:**

- Improve lighting.
- Keep the hand clearly visible.
- Test with different backgrounds.
- Review the quality and balance of the training data.
- Check the model's confidence threshold, if applicable.
- Evaluate the model on representative samples that were not used during training.

---

## Limitations

The performance of a hand gesture recognition system depends on several factors.

### Dataset Quality

Limited, imbalanced, or poorly labeled training data may cause a model to perform inconsistently on unfamiliar examples.

### Environmental Conditions

Lighting, shadows, camera quality, background clutter, and hand orientation can affect visual recognition.

### Hardware Constraints

Inference speed depends on the model architecture, image resolution, hardware, and software configuration.

### Model-Specific Behavior

A model can recognize only the patterns it has learned and the classes supported by its training configuration.

### Evaluation Requirements

Successful predictions on a small collection of images do not necessarily demonstrate reliable performance in real-world conditions.

The system should be evaluated under multiple conditions before being used in applications where recognition errors could have significant consequences.

---

## Future Improvements

Several improvements could extend the project.

- **Expand the dataset:** Include more samples covering different hand positions, lighting conditions, backgrounds, and users.
- **Improve class balance:** Ensure that the training data adequately represents each supported class.
- **Evaluate generalization:** Test on data collected from sources different from those used during training.
- **Improve prediction stability:** Investigate temporal smoothing or other techniques to reduce inconsistent predictions across frames.
- **Optimize inference:** Compare model sizes, image resolutions, and suitable inference backends.
- **Improve the web interface:** Make recognition results easier to understand and interact with.
- **Add structured evaluation reports:** Record metrics and configurations for each experiment.
- **Document model versions:** Keep track of the training configuration associated with each set of model weights.
- **Improve error handling:** Provide clear messages for camera access, model loading, and inference failures.
- **Explore gesture-based interaction:** Investigate how recognized gestures could be used in touchless interfaces or other interactive applications.

---

## Learning Outcomes

This project provides an opportunity to explore practical concepts in computer vision and machine learning.

Key learning areas include:

- Using Python for computer vision applications.
- Understanding the role of YOLOv8 in visual recognition.
- Exploring hand landmark processing with MediaPipe.
- Processing image and video input using OpenCV.
- Organizing datasets for training and evaluation.
- Understanding the importance of data quality.
- Evaluating model performance using appropriate metrics.
- Connecting machine-learning components to a Flask application.
- Managing Python dependencies and project environments.
- Organizing machine-learning resources in a version-controlled repository.
---

<p align="center">
  <b>Kenny YOLOv8 Hand Gesture Recognition</b><br>
  Exploring computer vision and deep learning for gesture-based interaction.
</p>
