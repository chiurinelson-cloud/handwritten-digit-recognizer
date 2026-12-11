"""A tiny neural network that learns the XOR pattern."""

import math
import random


def sigmoid(value):
    return 1 / (1 + math.exp(-value))


examples = [
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 0),
]

# Two hidden neurons let the network learn a pattern a single perceptron cannot.
random.seed(7)
input_weights = [[random.uniform(-1, 1) for _ in range(2)] for _ in range(2)]
hidden_biases = [0.0, 0.0]
output_weights = [random.uniform(-1, 1) for _ in range(2)]
output_bias = 0.0
learning_rate = 1.0

for epoch in range(20_000):
    for inputs, target in examples:
        hidden = [
            sigmoid(sum(inputs[i] * input_weights[h][i] for i in range(2)) + hidden_biases[h])
            for h in range(2)
        ]
        prediction = sigmoid(sum(hidden[h] * output_weights[h] for h in range(2)) + output_bias)

        # Backpropagation: send the output error backward and adjust weights.
        output_error = (target - prediction) * prediction * (1 - prediction)
        hidden_errors = [
            hidden[h] * (1 - hidden[h]) * output_weights[h] * output_error
            for h in range(2)
        ]

        for h in range(2):
            output_weights[h] += learning_rate * output_error * hidden[h]
            for i in range(2):
                input_weights[h][i] += learning_rate * hidden_errors[h] * inputs[i]
            hidden_biases[h] += learning_rate * hidden_errors[h]
        output_bias += learning_rate * output_error

print("XOR predictions after training:")
for inputs, target in examples:
    hidden = [
        sigmoid(sum(inputs[i] * input_weights[h][i] for i in range(2)) + hidden_biases[h])
        for h in range(2)
    ]
    probability = sigmoid(sum(hidden[h] * output_weights[h] for h in range(2)) + output_bias)
    answer = 1 if probability >= 0.5 else 0
    print(f"{inputs} -> {answer} (confidence {probability:.2f}, expected {target})")
