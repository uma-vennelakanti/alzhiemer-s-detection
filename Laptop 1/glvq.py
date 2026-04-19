import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler


class SKGLVQ(BaseEstimator, ClassifierMixin):
    """
    GLVQ-like classifier using scikit-learn only.
    Prototype learning + nearest neighbor distance classification.
    """

    def __init__(self, lr=0.01, n_iter=5):
        self.lr = lr
        self.n_iter = n_iter
        self.scaler = StandardScaler()

    def fit(self, X, y):
        # Scale features (LVQ requires scaling)
        X = self.scaler.fit_transform(X)

        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        # One prototype per class
        self.prototypes_ = np.zeros((n_classes, n_features))

        # Initialize prototypes as class means
        for i, cls in enumerate(self.classes_):
            self.prototypes_[i] = X[y == cls].mean(axis=0)

        # GLVQ-like training
        for _ in range(self.n_iter):
            for xi, yi in zip(X, y):
                # Distance from xi to prototypes
                dist = np.linalg.norm(self.prototypes_ - xi, axis=1)

                # Winner (closest prototype)
                winner = np.argmin(dist)

                # Update prototype (move closer or away)
                if self.classes_[winner] == yi:
                    # Move closer
                    self.prototypes_[winner] += self.lr * (xi - self.prototypes_[winner])
                else:
                    # Move away
                    self.prototypes_[winner] -= self.lr * (xi - self.prototypes_[winner])

        return self

    def predict(self, X):
        X = self.scaler.transform(X)

        # Compute distance to all prototypes
        dist = np.linalg.norm(self.prototypes_[None, :, :] - X[:, None, :], axis=2)

        # Closest prototype = class prediction
        idx = np.argmin(dist, axis=1)
        return self.classes_[idx]

    def predict_proba(self, X):
        X = self.scaler.transform(X)
        dist = np.linalg.norm(self.prototypes_[None, :, :] - X[:, None, :], axis=2)
        inv_dist = 1 / (dist + 1e-8)
        probs = inv_dist / inv_dist.sum(axis=1, keepdims=True)
        return probs
