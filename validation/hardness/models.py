import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FEATURES = {
    "time": ["q_time_slope"],
    "displacement": ["q_displacement_slope"],
    "both": ["q_time_slope", "q_displacement_slope"],
}
GRIDS = {
    "KNN": [dict(n_neighbors=k, weights="distance") for k in [3, 5, 9]],
    "RF": [
        dict(n_estimators=100, max_depth=d, min_samples_leaf=3, max_features=1.0)
        for d in [2, 4, None]
    ],
    "GB": [
        dict(n_estimators=100, learning_rate=0.05, max_depth=d, min_samples_leaf=3)
        for d in [1, 2, 3]
    ],
    "MLP": [
        dict(hidden_layer_sizes=h, alpha=1.0, solver="lbfgs", max_iter=2000)
        for h in [(4,), (8,), (8, 4)]
    ],
    "SVM": [dict(kernel="linear", C=c) for c in [0.1, 1.0, 10.0]]
    + [dict(kernel="rbf", C=c, gamma=g) for c in [0.1, 1.0, 10.0] for g in ["scale", 0.1]],
}


def model(f, p):
    if f == "KNN":
        m = KNeighborsClassifier(**p)
    elif f == "RF":
        m = RandomForestClassifier(**p, random_state=20261208, n_jobs=1)
    elif f == "GB":
        m = GradientBoostingClassifier(**p, random_state=20261208)
    elif f == "MLP":
        m = MLPClassifier(**p, random_state=20261208)
    else:
        m = SVC(**p, class_weight=None, random_state=20261101)
    return make_pipeline(StandardScaler(), m)


def score(y, p):
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    r = cm.diagonal() / cm.sum(1)
    precision = np.divide(cm.diagonal(), cm.sum(0), out=np.zeros(3), where=cm.sum(0) > 0)
    f = np.divide(2 * r * precision, r + precision, out=np.zeros(3), where=(r + precision) > 0)
    return dict(
        n=len(y),
        correct=int(cm.trace()),
        accuracy=float(np.mean(y == p)),
        balanced_accuracy=float(r.mean()),
        macro_f1=float(f.mean()),
        recalls=r.tolist(),
        confusion=cm.tolist(),
    )


def rank(s):
    return tuple(round(s[k], 12) for k in ["balanced_accuracy", "macro_f1", "accuracy"])
