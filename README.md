  # Perovskite_Octahedral_Reconstruction
  This repository implements denoising pipeline and the SOFS-based atomic mapping for octahedral tilt reconstruction in halide perovskite quantum dots. The workflow begins with S2SRED (Self2Self + Regularization by Denoising) — a stochastic, self-supervised deep denoising framework that suppresses shot noise in low-dose iDPC-STEM or HAADF-STEM images while preserving delicate atomic contrast essential for structural quantification. The denoised outputs are then used for quantitative mapping of PbX₆ octahedral tilt fields and bond-length distributions, serving as the input for lattice symmetry analysis, elastic strain inference, and AI-based structural reconstruction.
  
  
**Step 1 — S2SRED: Self-Supervised Denoising with Regularization by Denoising**

S2SRED augments the Self2Self (S2S) framework by incorporating a Regularization-by-Denoising (RED) prior to stabilize training and suppress overfitting to noise.
S2SRED trains a convolutional network using only the noisy STEM image itself — no clean targets are required.

Key Mechanisms

Stochastic self-prediction:
Each forward pass randomly masks a subset of pixels and predicts their values from the unmasked context.

Variance reduction:
Dropout and Bernoulli masking are applied both during training and inference; multiple stochastic passes are averaged for final predictions.

RED prior integration:
A non-trainable external denoiser (here BM3D) acts as a regularizer.
This ensures the network output remains consistent with the physical image manifold by penalizing deviations from BM3D-filtered structure.

ADMM optimization:
Alternates between:

Network update (masked MSE + quadratic proximity term)

RED update of auxiliary variable enforcing denoiser consistency

This hybrid prior preserves SNR-driven precision from self-supervision while injecting nonlocal structural priors, enabling faithful atomic-level denoising in the single-image regime.
