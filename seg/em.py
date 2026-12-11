"""EM for a 3-class Gaussian mixture with three choices of spatial prior.

All three methods share the same pieces:
    * 1-D Gaussian per tissue on normalised T1 intensity
    * K-Means initialisation with centres at 1/6, 3/6, 5/6 of the range (Bian 3.4)
    * E-step  p_ij  ~  pi_j * prior_ij * N(x_i | mu_j, sigma_j)
    * M-step  pi_j, mu_j, sigma_j as posterior-weighted averages (Bian Eqs. 12-13)
    * stop when the relative change of the log-likelihood is <= tol
    * MAP labelling, components ordered by mean (darkest=CSF, middle=GM, brightest=WM)

They differ only in prior_ij:
    gmm      prior_ij = 1                                   (no spatial term)
    mrf      prior_ij ~ exp(beta_j * mean_n p_nj)           (mean-field Potts, Kouw Eqs. 3/7;
                                                             no global pi, see `use_pi`)
    entropy  prior_ij ~ (1-E_i) * Psi_ij + E_i * Phi_ij     (Bian Eqs. 6-8)

Notes where we had to interpret Bian 2022:
    * Eq. 7 is printed as exp(-sum ...). Taken literally, more neighbour support for a
      class would LOWER its prior, which is anti-smoothing and contradicts the text.
      We use exp(+ weighted neighbour mean), the smoothing direction the paper describes.
    * Eq. 7 divides by N_i^2; we normalise the distance weights to sum to 1 instead
      (a constant rescaling).
    * Eq. 11 writes p(y_i | theta); we use the intensity likelihood p(x_i | theta).
    * Eq. 13 gives the variance; we take its square root for sigma.
    * Bian's omega (Eq. 12) is exactly the usual mixing weight pi, so it is shared by all
      three methods. That keeps the comparison about the spatial prior only.
    * Bian's stopping rule is |delta LL| <= 0.001 on a sum over ~400k voxels, which is
      far stricter than intended; we use a relative tolerance instead.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans

from .spatial import local_label_entropy, neighbour_kernel, neighbour_mean

K = 3
METHODS = ("gmm", "mrf", "entropy")
_EPS = 1e-12


@dataclass
class EMResult:
    labels: np.ndarray            # (N,) 1=CSF 2=GM 3=WM for voxels in the mask
    posterior: np.ndarray         # (N, K) columns ordered CSF, GM, WM
    mu: np.ndarray
    sigma: np.ndarray
    pi: np.ndarray
    n_iter: int
    converged: bool
    loglik: list = field(default_factory=list)


def kmeans_init(x: np.ndarray, centres: np.ndarray | None = None, seed: int = 0):
    """K-Means on intensities. Default centres: 1/6, 3/6, 5/6 of the intensity range."""
    lo, hi = float(x.min()), float(x.max())
    if centres is None:
        centres = lo + (hi - lo) * np.array([1 / 6, 3 / 6, 5 / 6])
    km = KMeans(n_clusters=K, init=np.asarray(centres, float).reshape(K, 1),
                n_init=1, max_iter=300, random_state=seed).fit(x[:, None])
    order = np.argsort(km.cluster_centers_.ravel())
    rank = np.empty(K, int)
    rank[order] = np.arange(K)
    lab = rank[km.labels_]
    mu = np.array([x[lab == k].mean() for k in range(K)])
    sigma = np.array([max(x[lab == k].std(), 1e-3) for k in range(K)])
    pi = np.bincount(lab, minlength=K) / x.size
    return mu, sigma, pi, lab


def _log_gauss(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return (-0.5 * np.log(2 * np.pi) - np.log(sigma)
            - 0.5 * ((x[:, None] - mu[None, :]) / sigma[None, :]) ** 2)


def segment(x: np.ndarray, mask: np.ndarray, spacing: tuple, method: str,
            beta: np.ndarray | None = None, max_iter: int = 100, tol: float = 1e-6,
            init_centres: np.ndarray | None = None, use_pi: bool | None = None,
            label_tol: float = 5e-4, init: str = "kmeans",
            init_prior: np.ndarray | None = None) -> EMResult:
    """Segment the voxels of one (cropped) volume.

    x     : (N,) normalised intensities of the voxels where mask is True
    mask  : boolean volume; x must equal volume[mask]
    beta  : (K,) Potts smoothness per class, required for method='mrf'
    use_pi: include the global mixing weight pi in the E-step. Default: True for 'gmm' and
            'entropy' (Bian's omega), False for 'mrf'. With the Potts prior, pi double-counts
            the class proportions (the learned beta already encodes them) and CSF collapses
            to ~0 voxels; HMRF-EM (Zhang et al. 2001) likewise uses no global pi.
    init  : 'kmeans' (default) or 'gmm' = warm start from a converged plain GMM
            (its mu, sigma, pi and posterior), so the spatial prior starts from sensible labels.
    init_centres, init_prior: starting K-Means centres and starting tissue prior (K,) that
            replaces the default pi (and Bian's 1/3 start). Used by the robustness test
            (Bian Experiment 2); None = the defaults (1/6, 3/6, 5/6 and 1/3).
    Stops when the relative log-likelihood change is <= tol, or when fewer than a
    fraction label_tol of voxels change label between iterations (the spatial methods
    settle into tiny oscillations of the log-likelihood rather than converging exactly).
    """
    if use_pi is None:
        use_pi = method != "mrf"
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if method == "mrf" and beta is None:
        raise ValueError("method='mrf' needs beta")

    n = x.size
    kernel = neighbour_kernel(spacing)
    if init == "gmm":
        g = segment(x, mask, spacing, "gmm", max_iter=max_iter, tol=tol,
                    init_centres=init_centres, label_tol=label_tol, init_prior=init_prior)
        mu, sigma, pi, post = g.mu.copy(), g.sigma.copy(), g.pi.copy(), g.posterior.copy()
    elif init == "kmeans":
        mu, sigma, pi, lab0 = kmeans_init(x, init_centres)
        post = np.eye(K)[lab0]                # previous posterior (K-Means labels at start)
        if init_prior is not None:
            pi = np.asarray(init_prior, float) / np.sum(init_prior)
    else:
        raise ValueError("init must be 'kmeans' or 'gmm'")

    # Bian's spatial prior psi: starts at 1/3 per tissue, or at init_prior for the robustness test
    start = np.full(K, 1.0 / K) if init_prior is None else np.asarray(init_prior, float) / np.sum(init_prior)
    prior_c = np.tile(start, (n, 1))
    lls: list[float] = []
    converged = False

    for it in range(1, max_iter + 1):
        # ---- spatial prior (log) --------------------------------------------------
        if method == "gmm":
            log_sp = 0.0
        elif method == "mrf":
            s = beta[None, :] * neighbour_mean(post, mask, kernel)
            log_sp = s - logsumexp(s, axis=1, keepdims=True)
        else:  # entropy (Bian)
            ent = local_label_entropy(post.argmax(1), mask, K)
            e_hat = ent / ent.max() if ent.max() > 0 else ent
            psi = np.exp(neighbour_mean(prior_c, mask, kernel))   # from neighbours' priors
            phi = np.exp(neighbour_mean(post, mask, kernel))      # from neighbours' posteriors
            comb = (1 - e_hat)[:, None] * psi + e_hat[:, None] * phi
            prior_c = comb / comb.sum(axis=1, keepdims=True)
            log_sp = np.log(prior_c + _EPS)

        # ---- E-step -------------------------------------------------------------
        log_pi = np.log(pi + _EPS)[None, :] if use_pi else 0.0
        log_joint = log_pi + log_sp + _log_gauss(x, mu, sigma)
        lse = logsumexp(log_joint, axis=1)
        prev_hard = post.argmax(1)
        post = np.exp(log_joint - lse[:, None])
        changed = float(np.mean(post.argmax(1) != prev_hard))
        ll = float(lse.sum())
        lls.append(ll)

        # ---- M-step -------------------------------------------------------------
        nk = post.sum(axis=0) + _EPS
        pi = nk / n
        mu = (post * x[:, None]).sum(axis=0) / nk
        sigma = np.sqrt((post * (x[:, None] - mu[None, :]) ** 2).sum(axis=0) / nk)
        sigma = np.maximum(sigma, 1e-3)

        if it > 1 and (abs(lls[-1] - lls[-2]) <= tol * abs(lls[-2]) or changed < label_tol):
            converged = True
            break

    # order components by mean so 1=CSF (darkest), 2=GM, 3=WM (brightest) on T1
    order = np.argsort(mu)
    post = post[:, order]
    return EMResult(labels=post.argmax(1) + 1, posterior=post, mu=mu[order],
                    sigma=sigma[order], pi=pi[order], n_iter=it, converged=converged,
                    loglik=lls)
