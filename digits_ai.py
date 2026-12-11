"""Train a simple model to recognize handwritten digits from 8x8 images."""

from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score


# Each image is an 8x8 grid. Its label is the digit (0 through 9).
digits = load_digits()
images = digits.images
features = digits.data
labels = digits.target

# Hold out some examples so we can measure performance on unseen images.
X_train, X_test, y_train, y_test, image_train, image_test = train_test_split(
    features,
    labels,
    images,
    test_size=0.2,
    random_state=42,
    stratify=labels,
)

# Compare models using only the training portion. Cross-validation repeatedly
# holds out a slice of the training data, so the final test set stays untouched.
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(C=10, gamma=0.001),
}

results = {}
for name, model in models.items():
    fold_scores = cross_val_score(model, X_train, y_train, cv=5)
    results[name] = (model, fold_scores.mean())
    print(f"{name} 5-fold training score: {fold_scores.mean():.1%} "
          f"(folds: {', '.join(f'{score:.1%}' for score in fold_scores)})")

# Select by cross-validation, then measure once on examples neither model saw.
best_name = max(results, key=lambda name: results[name][1])
model = results[best_name][0]
model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"\nSelected {best_name} by cross-validation.")
print(f"Final untouched test accuracy: {accuracy:.1%} "
      f"({sum(predictions == y_test)}/{len(y_test)} correct).\n")

# Show one held-out image. Higher pixel values are printed as denser symbols.
index = 0
print("Example image (each row is 8 pixels):")
for row in image_test[index]:
    print("".join(" .:-=+*#%@"[min(int(pixel), 9)] for pixel in row))

print(f"\n{best_name} prediction: {predictions[index]}")
print(f"Correct answer:   {y_test[index]}")

# Inspect a few mistakes to see which handwritten shapes confuse the model.
wrong_indices = [i for i, (guess, answer) in enumerate(zip(predictions, y_test)) if guess != answer]
print(f"\nMisclassified images: {len(wrong_indices)}")
for index in wrong_indices[:5]:
    print(f"\nPredicted {predictions[index]}, but the correct digit is {y_test[index]}:")
    for row in image_test[index]:
        print("".join(" .:-=+*#%@"[min(int(pixel), 9)] for pixel in row))
