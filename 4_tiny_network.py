"""4. Train a tiny neural network.

Learns XOR: answer 1 when exactly one input is 1. A single neuron cannot do
this, so there is a small hidden layer. All the maths is written out.
"""
import math
import random

DATA = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]
HIDDEN = 4
LEARNING_RATE = 0.5


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def forward(net, x):
    hidden = [sigmoid(w[0] * x[0] + w[1] * x[1] + w[2]) for w in net["hidden"]]
    total = sum(w * h for w, h in zip(net["out"], hidden)) + net["bias"]
    return hidden, sigmoid(total)


def train(steps=5000, seed=1, report=None):
    rng = random.Random(seed)
    net = {
        "hidden": [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(HIDDEN)],
        "out": [rng.uniform(-1, 1) for _ in range(HIDDEN)],
        "bias": 0.0,
    }
    for step in range(steps + 1):
        loss = 0.0
        for x, target in DATA:
            hidden, guess = forward(net, x)
            loss += (guess - target) ** 2
            # Backpropagation: how much did each weight add to the mistake?
            blame = (guess - target) * guess * (1 - guess)
            for i, h in enumerate(hidden):
                blame_h = blame * net["out"][i] * h * (1 - h)
                net["out"][i] -= LEARNING_RATE * blame * h
                net["hidden"][i][0] -= LEARNING_RATE * blame_h * x[0]
                net["hidden"][i][1] -= LEARNING_RATE * blame_h * x[1]
                net["hidden"][i][2] -= LEARNING_RATE * blame_h
            net["bias"] -= LEARNING_RATE * blame
        if report and step % 1000 == 0:
            report(step, loss / len(DATA))
    return net


if __name__ == "__main__":
    print("The mistake should shrink:")
    net = train(report=lambda step, loss: print(f"  step {step:5}  error {loss:.4f}"))
    print("\nWhat it learned:")
    for x, target in DATA:
        print(f"  {x} -> {forward(net, x)[1]:.2f}  (correct answer {target})")
