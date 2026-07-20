"""
predict.py
----------
Command-line script to predict a handwritten digit from an image file
using the trained model (model.h5).

Usage:
    python predict.py path/to/image.png
"""

import sys
import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Load an arbitrary image file and convert it into the
    784-length normalized vector the model expects.

    Steps: Resize to 28x28 -> Grayscale -> Invert (if needed)
           -> Normalize -> Flatten
    """
    img = Image.open(image_path).convert("L")  # grayscale
    img = img.resize((28, 28))

    img_array = np.array(img).astype("float32")

    # MNIST digits are white strokes on a black background.
    # If the uploaded image looks like black strokes on white
    # (average pixel is bright), invert it to match MNIST's convention.
    if img_array.mean() > 127:
        img_array = 255.0 - img_array

    img_array = img_array / 255.0
    img_array = img_array.reshape(1, 784)
    return img_array


def predict(image_path: str, model_path: str = "model.h5"):
    model = keras.models.load_model(model_path)
    x = preprocess_image(image_path)

    probabilities = model.predict(x, verbose=0)[0]
    digit = int(np.argmax(probabilities))
    confidence = float(np.max(probabilities)) * 100

    print(f"Predicted Digit: {digit}")
    print(f"Confidence: {confidence:.1f}%")
    return digit, confidence


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
        sys.exit(1)

    predict(sys.argv[1])
