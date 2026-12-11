"""Predict a digit from an image file using the trained handwritten-digit model."""

import sys

import numpy as np
from PIL import Image, ImageOps
from sklearn.datasets import load_digits
from sklearn.svm import SVC


def prepare_image(path):
    """Convert a dark digit on a light background to the dataset's 8x8 format."""
    image = Image.open(path).convert("L")
    image = ImageOps.autocontrast(ImageOps.invert(image))

    # Remove most empty margin, then add a little breathing room around the digit.
    mask = image.point(lambda pixel: 255 if pixel > 30 else 0)
    bounds = mask.getbbox()
    if bounds is None:
        raise ValueError("The image looks blank. Use a dark digit on a light background.")

    digit = image.crop(bounds)
    width, height = digit.size
    side = max(width, height) + max(2, max(width, height) // 4)
    canvas = Image.new("L", (side, side), 0)
    canvas.paste(digit, ((side - width) // 2, (side - height) // 2))

    small = canvas.resize((8, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(small, dtype=float) * (16 / 255)
    return pixels.reshape(1, 64), pixels


def prepare_text(path):
    """Read an 8x8 text drawing where # is ink and . is background."""
    with open(path, "r", encoding="utf-8") as file:
        rows = [line.strip() for line in file if line.strip()]

    if len(rows) != 8 or any(len(row) != 8 for row in rows):
        raise ValueError("A text drawing must have exactly 8 non-empty rows, each 8 characters wide.")
    if any(character not in "#.01" for row in rows for character in row):
        raise ValueError("Use only # or 1 for digit pixels, and . or 0 for blank pixels.")

    pixels = np.array(
        [[16 if character in "#1" else 0 for character in row] for row in rows],
        dtype=float,
    )
    return pixels.reshape(1, 64), pixels


if len(sys.argv) != 2:
    print("Usage: python .\\predict_digit.py path\\to\\your_digit.png")
    print("   or: python .\\predict_digit.py path\\to\\your_digit.txt")
    raise SystemExit(1)

try:
    if sys.argv[1].lower().endswith(".txt"):
        features, preview = prepare_text(sys.argv[1])
    else:
        features, preview = prepare_image(sys.argv[1])
except (OSError, ValueError) as error:
    print(f"Could not read the digit image: {error}")
    raise SystemExit(1)

# Train on all available examples before predicting the user's image.
digits = load_digits()
model = SVC(C=10, gamma=0.001)
model.fit(digits.data, digits.target)
prediction = model.predict(features)[0]

print("Your image, resized to 8x8:")
for row in preview:
    print("".join(" .:-=+*#%@"[min(int(pixel), 9)] for pixel in row))
print(f"\nPredicted digit: {prediction}")
