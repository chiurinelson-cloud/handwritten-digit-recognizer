"""Draw a digit and ask the trained model to recognize it."""

import json
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, simpledialog

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from sklearn.datasets import load_digits
from sklearn.svm import SVC


CANVAS_SIZE = 280
BRUSH_SIZE = 22
EXAMPLES_FILE = Path(__file__).with_name("my_digits.json")


class DigitApp:
    def __init__(self, root):
        self.root = root
        root.title("Draw a digit")
        root.resizable(False, False)

        tk.Label(root, text="Draw one digit (0–9), then click Predict.").pack(pady=(12, 6))
        self.canvas = tk.Canvas(
            root,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="white",
            highlightthickness=1,
            highlightbackground="#999999",
        )
        self.canvas.pack(padx=16)
        self.canvas.bind("<Button-1>", self.start_stroke)
        self.canvas.bind("<B1-Motion>", self.draw_stroke)

        buttons = tk.Frame(root)
        buttons.pack(pady=10)
        tk.Button(buttons, text="Predict", command=self.predict, width=12).pack(side="left", padx=5)
        tk.Button(buttons, text="Teach", command=self.teach, width=12).pack(side="left", padx=5)
        tk.Button(buttons, text="Clear", command=self.clear, width=12).pack(side="left", padx=5)

        self.result = tk.Label(root, text="Training the digit model…", font=("Segoe UI", 12))
        self.result.pack(pady=(0, 12))

        # Train the SVM once when the app opens, using all built-in examples.
        digits = load_digits()
        self.training_features = digits.data
        self.training_labels = digits.target
        self.custom_examples = self.load_custom_examples()
        self.train_model()

        # Keep a matching image behind the drawing canvas for preprocessing.
        self.drawing = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)
        self.pen = ImageDraw.Draw(self.drawing)
        self.previous_point = None
        self.result.config(text="Ready. Draw a digit!")

    def start_stroke(self, event):
        point = (event.x, event.y)
        self.previous_point = point
        radius = BRUSH_SIZE // 2
        self.pen.ellipse(
            (point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius),
            fill=0,
        )
        self.canvas.create_oval(
            point[0] - radius, point[1] - radius,
            point[0] + radius, point[1] + radius,
            fill="black", outline="black",
        )

    def draw_stroke(self, event):
        point = (event.x, event.y)
        if self.previous_point is not None:
            self.pen.line((self.previous_point, point), fill=0, width=BRUSH_SIZE)
            self.pen.ellipse(
                (point[0] - BRUSH_SIZE // 2, point[1] - BRUSH_SIZE // 2,
                 point[0] + BRUSH_SIZE // 2, point[1] + BRUSH_SIZE // 2),
                fill=0,
            )
            self.canvas.create_line(
                *self.previous_point, *point,
                fill="black", width=BRUSH_SIZE, capstyle=tk.ROUND, smooth=True,
            )
        self.previous_point = point

    def prepare_drawing(self):
        # The training images have bright strokes on a dark background.
        image = ImageOps.autocontrast(ImageOps.invert(self.drawing))
        bounds = image.point(lambda pixel: 255 if pixel > 30 else 0).getbbox()
        if bounds is None:
            return None

        digit = image.crop(bounds)
        width, height = digit.size
        side = max(width, height) + max(2, max(width, height) // 4)
        square = Image.new("L", (side, side), 0)
        square.paste(digit, ((side - width) // 2, (side - height) // 2))
        small = square.resize((8, 8), Image.Resampling.LANCZOS)
        pixels = np.asarray(small, dtype=float) * (16 / 255)
        return pixels.reshape(1, 64)

    def predict(self):
        features = self.prepare_drawing()
        if features is None:
            messagebox.showinfo("Draw a digit", "Draw a digit on the white canvas first.")
            return
        guess = self.model.predict(features)[0]
        self.result.config(text=f"I think this is: {guess}")

    def load_custom_examples(self):
        if not EXAMPLES_FILE.exists():
            return []
        try:
            with EXAMPLES_FILE.open("r", encoding="utf-8") as file:
                examples = json.load(file)
            return [
                item for item in examples
                if len(item.get("pixels", [])) == 64 and 0 <= item.get("label", -1) <= 9
            ]
        except (OSError, json.JSONDecodeError):
            messagebox.showwarning("Saved examples", "I couldn't read my_digits.json, so I will start without saved examples.")
            return []

    def train_model(self):
        features = self.training_features
        labels = self.training_labels
        weights = np.ones(len(labels))

        if self.custom_examples:
            custom_features = np.array([item["pixels"] for item in self.custom_examples], dtype=float)
            custom_labels = np.array([item["label"] for item in self.custom_examples], dtype=int)
            features = np.vstack((features, custom_features))
            labels = np.concatenate((labels, custom_labels))
            # Give each of your saved drawings extra influence during training.
            weights = np.concatenate((weights, np.full(len(custom_labels), 20.0)))

        self.model = SVC(C=10, gamma=0.001)
        self.model.fit(features, labels, sample_weight=weights)

    def teach(self):
        features = self.prepare_drawing()
        if features is None:
            messagebox.showinfo("Teach the model", "Draw a digit on the white canvas first.")
            return

        label = simpledialog.askinteger(
            "Teach the model",
            "What digit did you draw? Enter a number from 0 to 9:",
            parent=self.root,
            minvalue=0,
            maxvalue=9,
        )
        if label is None:
            return

        self.custom_examples.append({"pixels": features[0].tolist(), "label": label})
        with EXAMPLES_FILE.open("w", encoding="utf-8") as file:
            json.dump(self.custom_examples, file)
        self.train_model()
        self.result.config(text=f"Learned your example of {label}. Saved {len(self.custom_examples)} example(s).")

    def clear(self):
        self.canvas.delete("all")
        self.drawing = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)
        self.pen = ImageDraw.Draw(self.drawing)
        self.previous_point = None
        self.result.config(text="Ready. Draw a digit!")


if __name__ == "__main__":
    window = tk.Tk()
    DigitApp(window)
    window.mainloop()
