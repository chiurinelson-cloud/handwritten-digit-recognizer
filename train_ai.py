"""A tiny trainable AI: a perceptron that learns the AND rule."""

training_data = [
    ([0, 0], 0),
    ([0, 1], 0),
    ([1, 0], 0),
    ([1, 1], 1),
]

weights = [0.0, 0.0]
bias = 0.0
learning_rate = 0.1

for epoch in range(20):
    total_errors = 0
    for inputs, expected in training_data:
        score = sum(x * w for x, w in zip(inputs, weights)) + bias
        prediction = 1 if score >= 0.5 else 0
        error = expected - prediction

        # Adjust the model when its prediction is wrong.
        for i in range(len(weights)):
            weights[i] += learning_rate * error * inputs[i]
        bias += learning_rate * error
        total_errors += abs(error)

    print(f"Training round {epoch + 1:2}: {total_errors} errors")

print("\nLearned predictions:")
for inputs, expected in training_data:
    score = sum(x * w for x, w in zip(inputs, weights)) + bias
    prediction = 1 if score >= 0.5 else 0
    print(f"{inputs} -> {prediction} (expected {expected})")
