import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)

# Initialize 1 prototype per class (take first sample of each class)
classes = np.unique(ytr)
protos = np.array([Xtr[ytr==c][0] for c in classes])
proto_labels = classes.copy()

alpha = 0.01  # learning rate
epochs = 20

# Training
for _ in range(epochs):
    for xi, yi in zip(Xtr, ytr):
        # find closest prototype
        dists = np.linalg.norm(protos - xi, axis=1)
        j = np.argmin(dists)
        # update prototype
        if proto_labels[j] == yi:
            protos[j] += alpha * (xi - protos[j])
        else:
            protos[j] -= alpha * (xi - protos[j])

# Prediction
pred = []
for xi in Xte:
    j = np.argmin(np.linalg.norm(protos - xi, axis=1))
    pred.append(proto_labels[j])

print("LVQ Accuracy:", accuracy_score(yte, pred))
