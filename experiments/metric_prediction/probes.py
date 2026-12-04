"""Source-only logistic probes and probability calibration."""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def pipeline(c, settings):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=c, class_weight="balanced", solver="lbfgs", max_iter=settings["max_iter"]
        ),
    )


@dataclass
class Probe:
    estimator: object
    temperature: float
    c: float
    cv_mcc: float
    classes: int

    def predict(self, features):
        probabilities = []
        for start in range(0, len(features), 2048):
            logits = self.estimator.decision_function(np.asarray(features[start : start + 2048]))
            if logits.ndim == 1:
                logits = np.column_stack([np.zeros(len(logits)), logits])
            probabilities.append(softmax(logits / self.temperature, axis=1))
        if not probabilities:
            raise ValueError("Cannot predict an empty partition")
        result = np.concatenate(probabilities)
        if result.shape[1] != self.classes or not np.isfinite(result).all():
            raise ValueError("Invalid class probabilities")
        return result.argmax(axis=1), result


def fit_probe(features, labels, groups, train, reference, classes, settings, seed):
    if np.any(labels[train] < 0) or np.any(labels[reference] < 0):
        raise PermissionError("Probe attempted to use unavailable biological labels")
    if set(labels[train]) != set(range(classes)):
        raise ValueError("Training split lacks classes")
    x = np.asarray(features[train], dtype=np.float32)
    y, g = labels[train], groups[train]
    cv_splits = None
    for folds in range(min(settings["cv_folds"], len(np.unique(g))), 1, -1):
        candidate = list(
            StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(x, y, g)
        )
        if all(
            set(y[a]) == set(range(classes)) and set(y[b]) == set(range(classes))
            for a, b in candidate
        ):
            cv_splits = candidate
            break
    if cv_splits is None:
        raise ValueError("Insufficient grouped class coverage for probe cross-validation")
    candidates = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for c in settings["c_values"]:
            scores = []
            for a, b in cv_splits:
                model = pipeline(c, settings).fit(x[a], y[a])
                scores.append(matthews_corrcoef(y[b], model.predict(x[b])))
            candidates.append((float(np.mean(scores)), -float(c), float(c)))
        best_mcc, _, c = max(candidates)
        model = pipeline(c, settings).fit(x, y)
    if not np.array_equal(model.classes_, np.arange(classes)):
        raise ValueError("Unexpected fitted class order")
    logits = model.decision_function(np.asarray(features[reference]))
    if logits.ndim == 1:
        logits = np.column_stack([np.zeros(len(logits)), logits])
    truth = labels[reference]

    def loss(log_temperature):
        scaled = logits / np.exp(log_temperature)
        return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(truth)), truth]))

    lower, upper = settings["temperature_bounds"]
    fit = minimize_scalar(loss, method="bounded", bounds=(np.log(lower), np.log(upper)))
    if not fit.success:
        raise RuntimeError("Source-reference temperature calibration failed")
    return Probe(model, float(np.exp(fit.x)), c, best_mcc, classes)


def mcc(labels, prediction):
    if len(labels) == 0 or np.any(labels < 0):
        raise PermissionError("MCC requires permitted evaluation labels")
    return float(matthews_corrcoef(labels, prediction))
