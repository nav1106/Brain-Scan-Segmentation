"""Brain tissue segmentation (CSF / GM / WM) on MRBrainS13 T1 scans.

Three GMM-based methods that differ only in the spatial prior:
    gmm      - Method A: plain Gaussian mixture, no spatial information
    mrf      - Method B: GMM + mean-field Potts MRF prior (Kouw et al. 2019)
    entropy  - Method C: GMM + entropy-weighted spatial prior (Bian 2022)
"""
