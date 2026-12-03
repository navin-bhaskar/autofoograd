import numpy as np

from foograd import Linear, ReLU, Sequential, Tensor, cross_entropy


def test_mlp_overfits_tiny_dataset():
    rng = np.random.default_rng(seed=0)

    data = rng.normal(size=(8, 2))
    y = [0, 1, 2, 0, 1, 2, 0, 1]
    model = Sequential(Linear(2, 16, rng), ReLU(), Linear(16, 3, rng))

    lr = 0.5
    losses = []
    for _ in range(300):
        loss = cross_entropy(model(Tensor(data)), np.array(y))
        losses.append(float(loss.data))
        model.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.data -= lr * p.grad

    print(f"Losses first five steps: {losses[::5]}")
    print(f"Losses last fifty steps: {losses[::50]}")
    assert losses[-1] < losses[0]
    assert losses[-1] <= 0.05
    # compare accuracy
    logits = model(Tensor(data)).data
    preds = np.argmax(logits, axis=1)
    accuracy = np.mean(preds == y)
    print(f"Final accuracy: {accuracy}")
    assert accuracy == 1.0
