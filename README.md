# Handwritten Digit Recognizer

A beginner-friendly Python project that trains a model to recognize handwritten digits from 0 to 9. It includes a small drawing app, a way to teach the model with your own examples, and scripts that show how training and evaluation work.

## What it does

- Trains a Support Vector Machine (SVM) on scikit-learn's built-in handwritten digit dataset.
- Lets you draw a digit in a desktop window and see the model's prediction.
- Lets you label drawings with **Teach**. Your examples are saved locally in `my_digits.json` and used the next time the app starts.
- Compares an SVM and a Random Forest using cross-validation, then evaluates the selected model on held-out examples.
- Includes small from-scratch examples that demonstrate a perceptron and a neural network.

The built-in dataset contains small 8×8 digit images. A score on that dataset does not guarantee the app will recognize every person's handwriting.

## Requirements

- Python 3.10 or newer
- Tkinter, included with most standard Windows Python installations
- The packages listed in `requirements.txt`

## Setup

Open a terminal in this project folder and run:

```powershell
python -m pip install -r requirements.txt
```

## Run the drawing app

```powershell
python app.py
```

Draw one digit on the canvas, then choose **Predict** to get a guess. Choose **Teach** to label the drawing and save it as a local training example. Choose **Clear** to draw again.

Personal drawings are stored in `my_digits.json`. This file is excluded from Git so your examples stay local. If you clone this project, the app starts with the built-in dataset; teach it your handwriting as you use it.

## Other scripts

```powershell
python train_ai.py
python xor_ai.py
python digits_ai.py
```

- `train_ai.py` trains a simple perceptron to learn the AND rule.
- `xor_ai.py` trains a tiny neural network to learn XOR.
- `digits_ai.py` compares a Random Forest and an SVM on scikit-learn's digit dataset, using cross-validation for model selection and a separate test set for evaluation.

You can also classify an 8×8 text drawing or an image file:

```powershell
python predict_digit.py path\to\digit.txt
python predict_digit.py path\to\digit.png
```

For a text drawing, use eight rows of eight characters, with `#` for a digit pixel and `.` for the background. For an image, use a dark digit on a light background.

## Evaluation

In one run, the selected SVM classified 357 of 360 held-out dataset images correctly (99.2%). This measures performance on examples from the same small dataset, not on arbitrary photos or all handwriting styles.

## Project structure

```text
app.py             Drawing app and personalized examples
digits_ai.py       Model comparison and evaluation
predict_digit.py   Predict from a text drawing or image
train_ai.py        Perceptron learning example
xor_ai.py          Small neural network learning example
requirements.txt   Python package dependencies
```
