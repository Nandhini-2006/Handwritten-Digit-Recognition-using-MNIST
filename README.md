# 📌 Handwritten Digit Recognition using MNIST

A neural network that recognizes handwritten digits (0–9), with a Streamlit
web app for interactive drawing/upload-based predictions.

```
Input Image:
  ###
 #  #
    #
   #
  #
 #####

Output:
Predicted Digit: 2
Confidence: 99.4%
```

## Tech Stack
- Python
- TensorFlow / Keras
- Streamlit
- NumPy
- Matplotlib

## Dataset
**MNIST** — 70,000 grayscale images, 28×28 pixels, 10 classes (0–9)

| Split | Images |
|---|---|
| Training | 60,000 |
| Testing | 10,000 |

Each image = 28 × 28 = **784 pixels**

## Project Structure
```
MNIST-Digit-Recognizer/
│
├── train.py            # Trains the model and saves model.h5
├── predict.py           # CLI prediction on a single image
├── app.py                # Streamlit web app (draw or upload a digit)
├── model.h5              # Trained model (generated after running train.py)
├── requirements.txt
├── README.md
└── images/
      └── sample.png
```

## Setup
```bash
pip install -r requirements.txt
```

## 1. Train the model
```bash
python train.py
```
This downloads MNIST, trains the network, evaluates it on the test set,
and saves the trained model to `model.h5` (plus a training curve plot in
`images/training_history.png`).

## 2. Run the Streamlit app
```bash
streamlit run app.py
```
Then open the local URL Streamlit prints (usually `http://localhost:8501`).
You can either **draw a digit** on the canvas or **upload an image**, and the
app will show the predicted digit, confidence, and full probability chart.

## 3. (Optional) Predict from the command line
```bash
python predict.py path/to/image.png
```

## Workflow
```
Load MNIST Dataset
        │
        ▼
Normalize Images
        │
        ▼
Flatten 28×28 → 784
        │
        ▼
Dense Layer (128 neurons) → ReLU
        │
        ▼
Dense Layer (64 neurons) → ReLU
        │
        ▼
Output Layer (10 neurons) → Softmax
        │
        ▼
Predicted Digit
```

## Neural Network Architecture
```
Input (784 neurons)
      │
      ▼
Dense(128) → ReLU
      │
      ▼
Dense(64) → ReLU
      │
      ▼
Dense(10) → Softmax
```

## Why Flatten?
Neural networks (MLPs) expect 1D vectors, not 2D images, so a 28×28 image is
reshaped into a 784-length vector before being fed to the network.

```
[[0,   0,   255],        [0, 0, 255, 255, 120, 0]
 [255, 120, 0  ]]   →
```

## Activation Function — ReLU
```
f(x) = max(0, x)

-4 → 0
 8 → 8
```
ReLU makes learning faster and helps avoid vanishing gradients.

## Output Layer & Softmax
The output layer has `Dense(10)` — one neuron per digit. Softmax converts
raw scores into probabilities that sum to 1:
```
Before: [4.2, 1.3, 7.9]
After:  [0.02, 0.01, 0.97]
```
The digit with the highest probability is the prediction.

## Loss Function
**Sparse Categorical Cross-Entropy** — used because this is multi-class
classification with integer labels (0–9):
```
Loss = -log(predicted probability of correct class)
```
Lower loss is better.

## Optimizer
**Adam** — automatically adjusts the learning rate; a strong default choice.

## Model Compilation
```
Loss:      SparseCategoricalCrossentropy
Optimizer: Adam
Metric:    Accuracy
```

## Expected Training Progress
```
Epoch 1   → Accuracy ≈ 91%
Epoch 2   → Accuracy ≈ 95%
Epoch 5   → Accuracy ≈ 98%
Epoch 10  → Accuracy ≈ 99%
```

## Evaluation
```
Test Accuracy ≈ 98.2%
```
Meaning ~98 out of 100 digits are predicted correctly on unseen test data.

## Prediction Flow
```
New Image
   ↓
Resize to 28×28
   ↓
Grayscale
   ↓
Normalize
   ↓
Flatten
   ↓
Model
   ↓
Prediction → Digit
```

## Skills Covered
- Dataset preprocessing
- Image normalization
- Feedforward Neural Networks (MLP)
- ReLU activation
- Softmax classification
- Cross-entropy loss
- Backpropagation (handled by TensorFlow)
- Model training and evaluation
- Saving and loading trained models
- Building an interactive Streamlit UI
