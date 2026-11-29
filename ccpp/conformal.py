"""Prediction intervals with split conformal prediction.

Two flavours:
  * absolute-residual split conformal (constant-width band)
  * conformalised quantile regression, CQR (Romano et al., 2019),
    which lets the width change with the input

Both give finite-sample marginal coverage >= 1 - alpha *if* the
calibration and test data are exchangeable. The extrapolation experiment
is there to check what happens when they are not.
"""
import numpy as np
from sklearn.base import clone


def _conformal_quantile(scores, alpha):
    n = len(scores)
    q = np.ceil((n + 1) * (1 - alpha)) / n
    return np.quantile(scores, min(q, 1.0), method="higher")


class SplitConformal:
    def __init__(self, model, alpha=0.1):
        self.model = model
        self.alpha = alpha

    def fit(self, X_fit, y_fit, X_cal, y_cal):
        self.model_ = clone(self.model).fit(X_fit, y_fit)
        resid = np.abs(np.asarray(y_cal) - self.model_.predict(X_cal))
        self.q_ = _conformal_quantile(resid, self.alpha)
        return self

    def predict(self, X):
        p = self.model_.predict(X)
        return p, p - self.q_, p + self.q_


class CQR:
    """lo_model / hi_model should be quantile regressors for alpha/2 and 1-alpha/2."""

    def __init__(self, lo_model, hi_model, alpha=0.1):
        self.lo_model, self.hi_model, self.alpha = lo_model, hi_model, alpha

    def fit(self, X_fit, y_fit, X_cal, y_cal):
        self.lo_ = clone(self.lo_model).fit(X_fit, y_fit)
        self.hi_ = clone(self.hi_model).fit(X_fit, y_fit)
        y_cal = np.asarray(y_cal)
        scores = np.maximum(self.lo_.predict(X_cal) - y_cal, y_cal - self.hi_.predict(X_cal))
        self.q_ = _conformal_quantile(scores, self.alpha)
        return self

    def predict(self, X):
        lo = self.lo_.predict(X) - self.q_
        hi = self.hi_.predict(X) + self.q_
        return (lo + hi) / 2, lo, hi


def coverage_and_width(y, lo, hi):
    y = np.asarray(y)
    return float(np.mean((y >= lo) & (y <= hi))), float(np.mean(hi - lo))
