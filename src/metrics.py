"""Classification metrics and validation-only threshold selection."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    roc_auc_score,
)


def select_threshold(labels, probabilities):
    candidates = np.unique(np.r_[np.linspace(0.02, 0.98, 193), probabilities])
    order = np.argsort(probabilities, kind="stable")
    sorted_labels, sorted_scores = np.asarray(labels)[order], probabilities[order]
    cuts = np.searchsorted(sorted_scores, candidates, side="left")
    cumulative = np.r_[0, np.cumsum(sorted_labels)]
    positive, negative = cumulative[-1], len(labels) - cumulative[-1]
    fn, tn = cumulative[cuts], cuts - cumulative[cuts]
    tp, fp = positive - fn, negative - tn
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    scores = np.divide(
        tp * tn - fp * fn,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator > 0,
    )
    best = np.lexsort((np.arange(len(candidates)), np.abs(candidates - 0.5), -scores))[
        0
    ]
    return float(candidates[best])


def classification_metrics(labels, scores, threshold):
    predicted = (scores >= threshold).astype(int)
    return dict(
        roc_auc=float(roc_auc_score(labels, scores))
        if len(np.unique(labels)) == 2
        else float("nan"),
        pr_auc=float(average_precision_score(labels, scores))
        if len(np.unique(labels)) == 2
        else float("nan"),
        mcc=float(matthews_corrcoef(labels, predicted)),
        balanced_accuracy=float(balanced_accuracy_score(labels, predicted))
        if len(np.unique(labels)) == 2
        else float("nan"),
        f1=float(f1_score(labels, predicted, zero_division=0)),
        precision=float(precision_score(labels, predicted, zero_division=0)),
    )
