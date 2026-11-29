# Emotion Detection Using CNN

A deep learning-based facial emotion recognition project that uses a **Convolutional Neural Network (CNN)** built with TensorFlow and Keras to classify human facial expressions into seven different emotion categories.

The project uses the FER2013 dataset and implements an end-to-end workflow covering dataset loading, image preprocessing, CNN model development, training, and emotion prediction.

## Project Overview

Facial Emotion Detection is a computer vision task that identifies human emotions from facial expressions.

This project trains a custom CNN to recognize seven emotion categories from grayscale facial images. The model processes 48 × 48 pixel images and predicts the corresponding emotion using a Softmax output layer.

## Features

- Facial emotion classification into seven categories.
- Custom CNN architecture using TensorFlow and Keras.
- FER2013 dataset integration through KaggleHub.
- Grayscale image preprocessing.
- Image resizing and normalization.
- Dropout regularization to reduce overfitting.
- Prediction using Softmax probabilities.
- Google Colab-compatible training workflow.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | CNN model development |
| NumPy | Numerical operations |
| Pandas | Data handling |
| KaggleHub | Dataset downloading |
| Google Colab | Model training environment |

## Dataset

The project uses the **FER2013 (Facial Expression Recognition 2013)** dataset.

Dataset source: [FER2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)

| Dataset Split | Number of Images |
|---|---:|
| Training | 28,709 |
| Testing / Validation | 7,178 |
| Total | 35,887 |

### Emotion Categories

The model identifies seven emotion classes:

1. Angry
2. Disgust
3. Fear
4. Happy
5. Sad
6. Surprise
7. Neutral

### Image Preprocessing

- Images resized to 48 × 48 pixels.
- Converted to grayscale.
- Batch size set to 32.
- Pixel values normalized to the range [0, 1].

## CNN Architecture

The project implements a Sequential CNN architecture.

| Layer | Configuration |
|---|---|
| Input | 48 × 48 × 1 |
| Conv2D | 32 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Conv2D | 64 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Flatten | Feature vector |
| Dense | 1024 neurons, ReLU |
| Dropout | 0.5 |
| Output | 7 neurons, Softmax |

**Training configuration:**
- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Evaluation Metric: Accuracy
- Training Epochs: 10

## Model Performance

The notebook's recorded training results:

| Metric | Result |
|---|---:|
| Training Accuracy | 56.21% |
| Validation Accuracy | 40.89% |

*These values represent the final recorded epoch in the notebook. They are not a guarantee of performance on unseen real-world images.*

## Project Structure

```text
Emotion-Detection/
│
├── Emotion_Detection.ipynb  # Dataset loading, CNN training and prediction
└── README.md                # Project documentation
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/sahilc497/Emotion-Detection.git
cd Emotion-Detection
```

### 2. Install Dependencies

```bash
pip install tensorflow numpy pandas kagglehub matplotlib
```

### 3. Open the Notebook

Open `Emotion_Detection.ipynb` using Google Colab or Jupyter Notebook.

You can also launch it directly in Google Colab:

[Open in Google Colab](https://colab.research.google.com/github/sahilc497/Emotion-Detection/blob/main/Emotion_Detection.ipynb)

### 4. Download the Dataset

The notebook uses KaggleHub to download FER2013:

```python
import kagglehub

path = kagglehub.dataset_download("msambare/fer2013")
```

### 5. Train the Model

Execute the notebook cells to:

1. Download and load the FER2013 dataset.
2. Prepare training and validation datasets.
3. Build the CNN architecture.
4. Compile the model.
5. Train for 10 epochs.
6. Generate predictions for facial images.

## Prediction Workflow

1. Provide a facial image.
2. Convert the image to grayscale.
3. Resize it to 48 × 48 pixels.
4. Normalize pixel values.
5. Pass the image through the trained CNN.
6. Apply Softmax to obtain class probabilities.
7. Select the emotion with the highest predicted probability.

## Future Improvements

- Increase model accuracy through hyperparameter tuning.
- Implement data augmentation to improve generalization.
- Experiment with deeper CNN architectures.
- Explore transfer learning for facial emotion recognition.
- Add confusion matrix and classification report.
- Save the trained model in `.keras` format.
- Develop a Streamlit or Flask application for real-time emotion detection.
- Integrate webcam-based facial emotion recognition.

## Author

**Sahil Chavan**

GitHub: [sahilc497](https://github.com/sahilc497)

---

*This project demonstrates the application of convolutional neural networks and computer vision techniques for facial expression recognition.*
