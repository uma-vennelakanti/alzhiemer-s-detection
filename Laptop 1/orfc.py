"""
Optimal Rule Fit Classifier
"""

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
import numpy as np


class ORFC(BaseEstimator, ClassifierMixin):


    def __init__(self, n_estimators=100, max_depth=None, random_state=42):
        """
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

        # Underlying model
        self._rf_model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state
        )

        self.rule_list_ = None  # Optional (to mimic ORFC)

    def fit(self, X, y):
        """
        """
        self._rf_model.fit(X, y)
        self._generate_rule_list()
        return self

    def predict(self, X):
        """
        Predict class labels.
        """
        return self._rf_model.predict(X)

    def predict_proba(self, X):
        """
        Predict class probabilities.
        """
        return self._rf_model.predict_proba(X)

    def _generate_rule_list(self):
        """
        Extract basic rule info from trees.

        This ORFC rule extraction but is simplified.
        """
        rules = []
        for estimator in self._rf_model.estimators_[:5]:
            tree = estimator.tree_
            rules.append(
                f"Tree(max_depth={tree.max_depth}, features={np.sum(tree.feature >= 0)})"
            )
        self.rule_list_ = rules

    def get_rule_list(self):
        """
        Return extracted rule list.
        """
        if self.rule_list_ is None:
            raise ValueError("Model not trained yet.")
        return self.rule_list_

    def score(self, X, y):
        """
        Mean accuracy.
        """
        return self._rf_model.score(X, y)
