"""Learning the Potts smoothness beta from ground-truth segmentations (Kouw et al. 2019, Sec. 3).

Pseudo-likelihood of the local Potts model:
    log p(y_i | neighbours, beta) = beta_{y_i} * f_{i,y_i} - log sum_k exp(beta_k * f_ik)
where f_ik is the distance-weighted fraction of i's 26 neighbours labelled k. This is the
same neighbour feature that em.segment(method='mrf') uses, so the learned beta is on the
right scale. The objective is concave in beta, so L-BFGS-B with beta >= 0 finds the optimum.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from .em import K
from .spatial import neighbour_kernel, neighbour_mean


def potts_features(labels: np.ndarray, mask: np.ndarray, spacing: tuple):
    """One-hot ground truth Y and neighbour fractions F, both (N, K), for in-mask voxels."""
    y = np.eye(K)[labels[mask].astype(int) - 1]
    f = neighbour_mean(y, mask, neighbour_kernel(spacing))
    return y, f


def fit_beta(subjects) -> np.ndarray:
    """subjects: iterable of (labels, mask, spacing). Returns beta (K,) for CSF, GM, WM."""
    ys, fs = zip(*(potts_features(lab, m, sp) for lab, m, sp in subjects))
    y, f = np.concatenate(ys), np.concatenate(fs)
    n = y.shape[0]
    yf = (y * f).sum(axis=0)

    def neg_ll(beta):
        s = f * beta[None, :]
        val = -((y * s).sum() - logsumexp(s, axis=1).sum()) / n
        grad = -(yf - (softmax(s, axis=1) * f).sum(axis=0)) / n
        return val, grad

    res = minimize(neg_ll, x0=np.ones(K), jac=True, method="L-BFGS-B",
                   bounds=[(0.0, None)] * K)
    return res.x
