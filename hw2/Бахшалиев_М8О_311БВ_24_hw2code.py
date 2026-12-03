import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector, min_samples_leaf=1):
    feature_vector = np.asarray(feature_vector)
    target_vector = np.asarray(target_vector)

    order = np.argsort(feature_vector, kind="stable")
    x = feature_vector[order]
    y = target_vector[order]

    valid = np.flatnonzero(x[1:] != x[:-1])
    n = len(x)

    n_left = valid + 1
    n_right = n - n_left
    mask = (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)
    valid, n_left, n_right = valid[mask], n_left[mask], n_right[mask]

    if len(valid) == 0:
        return np.array([]), np.array([]), None, None

    thresholds = (x[valid] + x[valid + 1]) / 2

    ones_left = np.cumsum(y == 1)[valid]
    ones_right = (y == 1).sum() - ones_left

    p1_left = ones_left / n_left
    p1_right = ones_right / n_right
    h_left = 1 - p1_left ** 2 - (1 - p1_left) ** 2
    h_right = 1 - p1_right ** 2 - (1 - p1_right) ** 2

    ginis = -n_left / n * h_left - n_right / n * h_right

    best = np.argmax(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _make_leaf(self, sub_y, node):
        node["type"] = "terminal"
        node["class"] = Counter(sub_y).most_common(1)[0][0]

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        if self.max_depth is not None and depth >= self.max_depth:
            self._make_leaf(sub_y, node)
            return

        if self.min_samples_split is not None and len(sub_y) < self.min_samples_split:
            self._make_leaf(sub_y, node)
            return

        min_leaf = 1 if self.min_samples_leaf is None else self.min_samples_leaf

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self.feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature].astype(float)
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    current_click = clicks[key] if key in clicks else 0
                    ratio[key] = current_click / current_count
                sorted_categories = list(map(lambda x: x[0], sorted(ratio.items(), key=lambda x: x[1])))
                categories_map = dict(zip(sorted_categories, range(len(sorted_categories))))

                feature_vector = np.array([categories_map[x] for x in sub_X[:, feature]])
            else:
                raise ValueError

            if len(np.unique(feature_vector)) < 2:
                continue

            _, _, threshold, gini = find_best_split(feature_vector, sub_y, min_leaf)
            if threshold is None:
                continue

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                else:
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] < threshold, categories_map.items())))

        if feature_best is None:
            self._make_leaf(sub_y, node)
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = threshold_best
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[np.logical_not(split)], sub_y[np.logical_not(split)], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self.feature_types[feature] == "real":
            go_left = x[feature] < node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]

        if go_left:
            return self._predict_node(x, node["left_child"])
        return self._predict_node(x, node["right_child"])

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        predicted = []
        for x in np.asarray(X):
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
