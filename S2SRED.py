"""
S2SRED: Self2Self + Regularization-by-Denoising (BM3D)
for single-image denoising and octahedral-tilt reconstruction pre-processing.

Architecture:
    - Encoder-decoder with 5 encoder blocks (EB1–EB5) and 4 decoder blocks (DB1–DB4)
    - Constant encoder width F = 64, partial conv + LReLU + max-pool (except EB5, no pool)
    - Decoder: upsample ×2, concat skip, two Dropout-Conv-LReLU layers per DB1–DB3
    - DB4: upsample, concat skip, then 3-layer taper 128→64→32→C (C = channels)
    - Dropout kept ON at test time for Monte-Carlo ensembling.

RED / ADMM:
    - External denoiser: BM3D with σ = 15/255
    - RED regularization weight λ = 0.2
    - ADMM penalty μ = 1.0
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Optional BM3D dependency: pip install bm3d
try:
    from bm3d import bm3d
    _HAS_BM3D = True
except ImportError:
    _HAS_BM3D = False
    print(
        "[WARN] bm3d package not found. "
        "Install `bm3d` for RED updates, or plug in your own denoiser."
    )


# -------------------------------------------------------------------------
#  Partial Convolution layer (mask-aware conv, used in encoder)
# -------------------------------------------------------------------------

class PartialConv2d(nn.Module):
    """
    Minimal partial convolution implementation.

    If a binary mask is given, only valid (non-masked) pixels contribute
    to the convolution and the output is re-normalized by the number
    of valid samples in the kernel footprint.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )
        # Separate conv for the mask to count valid inputs
        self.mask_conv = nn.Conv2d(
            1,
            1,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        # Kernel of ones counts the number of valid entries
        torch.nn.init.constant_(self.mask_conv.weight, 1.0)
        self.mask_conv.weight.requires_grad_(False)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """
        x:    (B, C, H, W)
        mask: (B, 1, H, W) with {0,1}. If None, all ones.
        """
        if mask is None:
            mask = torch.ones(
                x.size(0), 1, x.size(2), x.size(3),
                device=x.device, dtype=x.dtype
            )

        with torch.no_grad():
            mask_out = self.mask_conv(mask)
            # Avoid division by zero
            eps = 1e-8
            valid = mask_out > 0
            inv_mask = torch.zeros_like(mask_out)
            inv_mask[valid] = 1.0 / (mask_out[valid] + eps)

        # Apply mask to input
        x_masked = x * mask
        out = self.conv(x_masked)

        # Re-normalize by number of valid samples
        out = out * inv_mask

        # Updated binary mask (where at least one valid pixel contributed)
        new_mask = (mask_out > 0).float()

        return out, new_mask


# -------------------------------------------------------------------------
#  Encoder / Decoder blocks
# -------------------------------------------------------------------------

class EncoderBlock(nn.Module):
    """
    EB1–EB4: PartialConv + LReLU + MaxPool
    EB5:     PartialConv + LReLU (no pooling)
    """

    def __init__(self, in_ch: int, out_ch: int, use_pool: bool = True):
        super().__init__()
        self.use_pool = use_pool
        self.pconv = PartialConv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        if use_pool:
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        x, mask = self.pconv(x, mask)
        x = self.act(x)
        if self.use_pool:
            x_down = self.pool(x)
            mask_down = F.avg_pool2d(mask, kernel_size=2, stride=2)
            # Keep binary mask
            mask_down = (mask_down > 0.5).float()
            return x, x_down, mask_down
        else:
            return x, x, mask


class DecoderBlock(nn.Module):
    """
    DB1–DB3: upsample, concat skip (same scale), two Dropout-Conv-LReLU layers
    """

    def __init__(
        self,
        in_ch: int,   # channels after concatenation
        out_ch: int,  # channels for convs in this block
        dropout_p: float = 0.3,
    ):
        super().__init__()
        self.dropout1 = nn.Dropout2d(p=dropout_p)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.act1 = nn.LeakyReLU(0.1, inplace=True)

        self.dropout2 = nn.Dropout2d(p=dropout_p)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.act2 = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # Upsample by factor of two, concat with skip
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)

        x = self.dropout1(x)
        x = self.conv1(x)
        x = self.act1(x)

        x = self.dropout2(x)
        x = self.conv2(x)
        x = self.act2(x)
        return x


class FinalDecoderBlock(nn.Module):
    """
    DB4: upsample, concat EB1, three-layer taper 128→64→32→C.
    """

    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.3):
        super().__init__()
        self.dropout1 = nn.Dropout2d(p=dropout_p)
        self.conv1 = nn.Conv2d(in_ch, 128, kernel_size=3, stride=1, padding=1)
        self.act1 = nn.LeakyReLU(0.1, inplace=True)

        self.dropout2 = nn.Dropout2d(p=dropout_p)
        self.conv2 = nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.act2 = nn.LeakyReLU(0.1, inplace=True)

        self.dropout3 = nn.Dropout2d(p=dropout_p)
        self.conv3 = nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1)
        self.act3 = nn.LeakyReLU(0.1, inplace=True)

        self.out = nn.Conv2d(32, out_ch, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)

        x = self.dropout1(x)
        x = self.conv1(x)
        x = self.act1(x)

        x = self.dropout2(x)
        x = self.conv2(x)
        x = self.act2(x)

        x = self.dropout3(x)
        x = self.conv3(x)
        x = self.act3(x)

        x = self.out(x)
        return x


# -------------------------------------------------------------------------
#  S2SRED Network
# -------------------------------------------------------------------------

class S2SREDNet(nn.Module):
    """
    Encoder-decoder network tailored for Self2Self training.
    All encoder blocks use constant width F = 64 for stable single-image optimization.
    """

    def __init__(self, in_channels: int = 1, base_width: int = 64, dropout_p: float = 0.3):
        super().__init__()
        Fw = base_width

        # Encoder
        self.eb1 = EncoderBlock(in_channels, Fw, use_pool=True)
        self.eb2 = EncoderBlock(Fw, Fw, use_pool=True)
        self.eb3 = EncoderBlock(Fw, Fw, use_pool=True)
        self.eb4 = EncoderBlock(Fw, Fw, use_pool=True)
        self.eb5 = EncoderBlock(Fw, Fw, use_pool=False)

        # Decoder
        # DB1/2/3 receive 128+64=192 input channels (upsampled 64/128 + 64 skip),
        # but we project to 128 internal channels for both convs.
        self.db1 = DecoderBlock(in_ch=Fw + Fw, out_ch=128, dropout_p=dropout_p)  # 1/8 scale
        self.db2 = DecoderBlock(in_ch=128 + Fw, out_ch=128, dropout_p=dropout_p) # 1/4
        self.db3 = DecoderBlock(in_ch=128 + Fw, out_ch=128, dropout_p=dropout_p) # 1/2
        self.db4 = FinalDecoderBlock(in_ch=128 + Fw, out_ch=in_channels, dropout_p=dropout_p)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: masked noisy input (Self2Self input)
        mask: binary visibility mask used in partial convs.
        """
        # Encoder
        e1, x1, m1 = self.eb1(x, mask)   # e1: full-res features, x1: 1/2,  m1: 1/2
        e2, x2, m2 = self.eb2(x1, m1)    # 1/4
        e3, x3, m3 = self.eb3(x2, m2)    # 1/8
        e4, x4, m4 = self.eb4(x3, m3)    # 1/16
        e5, x5, m5 = self.eb5(x4, m4)    # 1/16, no further down-sampling

        # Decoder
        d1 = self.db1(x5, e4)           # 1/8
        d2 = self.db2(d1, e3)           # 1/4
        d3 = self.db3(d2, e2)           # 1/2
        out = self.db4(d3, e1)          # 1×

        return out


# -------------------------------------------------------------------------
#  Self2Self masking utilities
# -------------------------------------------------------------------------

def bernoulli_mask_like(x: torch.Tensor, p_visible: float = 0.5) -> torch.Tensor:
    """
    Generate a Bernoulli mask r with P(r=1)=p_visible.
    1 means "visible to the network" (kept in input), 0 means "held-out" (used in loss).
    """
    return torch.bernoulli(torch.full_like(x[:, :1, ...], p_visible))


def apply_s2s_mask(y: torch.Tensor, r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    y: noisy image (B, C, H, W)
    r: visibility mask (B, 1, H, W)
    Returns:
        y_tilde: masked input
        m_loss:  mask for loss (1 - r)
    """
    y_tilde = r * y
    m_loss = 1.0 - r
    return y_tilde, m_loss


# -------------------------------------------------------------------------
#  BM3D-based RED operator
# -------------------------------------------------------------------------

def bm3d_denoise_batch(x: torch.Tensor, sigma: float = 15.0 / 255.0) -> torch.Tensor:
    """
    Apply BM3D channel-wise to a batch tensor x in [0,1].

    x: (B, C, H, W)
    Returns: denoised tensor of same shape.
    """
    if not _HAS_BM3D:
        raise RuntimeError("bm3d package not installed. Install it or replace bm3d_denoise_batch.")

    x_np = x.detach().cpu().numpy()
    out_list = []
    for b in range(x_np.shape[0]):
        ch_list = []
        for c in range(x_np.shape[1]):
            ch = x_np[b, c]
            den = bm3d(ch, sigma_psd=sigma)
            ch_list.append(den)
        out_list.append(ch_list)

    out = torch.tensor(out_list, dtype=x.dtype, device=x.device)
    return out


def red_update(
    x: torch.Tensor,
    g: torch.Tensor,
    u: torch.Tensor,
    lam: float,
    mu: float,
    sigma_bm3d: float = 15.0 / 255.0,
) -> torch.Tensor:
    """
    Single RED / ADMM update for x:
        x^{k+1} = argmin_x λ ρ(x) + (μ/2)||x - g - u||^2
    With RED prior ρ(x) = (1/2) x^T (x - f(x)),
    the fixed-point update simplifies to:
        x ← (f(g+u) + μ (g+u)) / (1 + μ)
    up to λ scaling. Here we absorb λ into μ for simplicity.

    In practice, we denoise v = g+u with BM3D and mix them.
    """
    v = g + u
    f_v = bm3d_denoise_batch(v, sigma=sigma_bm3d)
    # Weight λ can be incorporated via effective μ; here we keep explicit:
    alpha = lam / (lam + mu)
    beta = mu / (lam + mu)
    x_next = alpha * f_v + beta * v
    return x_next


# -------------------------------------------------------------------------
#  Trainer with ADMM-style S2S + RED optimization
# -------------------------------------------------------------------------

class S2SREDTrainer:
    """
    Handles:
        - Self2Self masking and masked-MSE loss
        - ADMM splitting between network parameters φ and latent image x
        - RED step via BM3D
        - Monte-Carlo dropout inference.
    """

    def __init__(
        self,
        model: S2SREDNet,
        lam_red: float = 0.2,
        mu_admm: float = 1.0,
        lr: float = 1e-4,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.lam_red = lam_red
        self.mu_admm = mu_admm
        self.device = device
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)

    def s2s_loss(
        self,
        pred: torch.Tensor,
        y: torch.Tensor,
        m_loss: torch.Tensor,
        x: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        """
        Masked MSE + ADMM quadratic penalty:
            L = ||m ⊙ (pred - y)||^2 + (μ/2)||pred - x + u||^2
        """
        mse_term = (m_loss * (pred - y)) ** 2
        mse_term = mse_term.mean()

        quad_term = 0.5 * self.mu_admm * ((pred - x + u) ** 2).mean()
        return mse_term + quad_term

    @torch.no_grad()
    def init_x_u(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Initialize x and dual variable u.
        A simple choice is x = y, u = 0.
        """
        x = y.clone().to(self.device)
        u = torch.zeros_like(x)
        return x, u

    def train_single_image(
        self,
        y: torch.Tensor,
        num_outer_iters: int = 20,
        iters_per_outer: int = 50,
        p_visible: float = 0.5,
        sigma_bm3d: float = 15.0 / 255.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        y: noisy image in [0,1], shape (1, C, H, W)
        Returns:
            x: final RED-regularized estimate
            y_hat: final network output G(ỹ)
        """
        self.model.train()
        y = y.to(self.device)

        # ADMM initialization
        x, u = self.init_x_u(y)

        for outer in range(num_outer_iters):
            # --- (1) Network update (φ-step) ---
            for _ in range(iters_per_outer):
                r = bernoulli_mask_like(y, p_visible=p_visible).to(self.device)
                y_tilde, m_loss = apply_s2s_mask(y, r)

                self.opt.zero_grad()
                pred = self.model(y_tilde, mask=r)
                loss = self.s2s_loss(pred, y, m_loss, x, u)
                loss.backward()
                self.opt.step()

            # --- (2) RED update (x-step) ---
            with torch.no_grad():
                # Evaluate current network on full noisy image (no masking)
                g = self.model(y, mask=torch.ones_like(y[:, :1, ...]))
                x = red_update(
                    x=x,
                    g=g,
                    u=u,
                    lam=self.lam_red,
                    mu=self.mu_admm,
                    sigma_bm3d=sigma_bm3d,
                )

                # --- (3) Dual variable update ---
                u = u + g - x

            print(
                f"[Outer {outer+1}/{num_outer_iters}] "
                f"S2SRED: last_loss={loss.item():.4e}"
            )

        # Final prediction g = G(y)
        self.model.eval()
        with torch.no_grad():
            y_hat = self.model(y, mask=torch.ones_like(y[:, :1, ...]))

        return x, y_hat

    @torch.no_grad()
    def mc_denoise(
        self,
        y: torch.Tensor,
        num_samples: int = 50,
        p_visible: float = 0.5,
    ) -> torch.Tensor:
        """
        Monte-Carlo Self2Self inference:
            - Keep dropout active to sample multiple predictions
            - Average them to obtain the final estimate
        """
        self.model.train()  # keep dropout ON, no BatchNorm in this net
        y = y.to(self.device)
        preds = []

        for _ in range(num_samples):
            r = bernoulli_mask_like(y, p_visible=p_visible).to(self.device)
            y_tilde, _ = apply_s2s_mask(y, r)
            pred = self.model(y_tilde, mask=r)
            preds.append(pred)

        preds = torch.stack(preds, dim=0)  # (N, B, C, H, W)
        mean_pred = preds.mean(dim=0)
        return mean_pred


# -------------------------------------------------------------------------
#  Example usage
# -------------------------------------------------------------------------

if __name__ == "__main__":
    # Example: single grayscale image of size 1024×1024
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Dummy noisy image in [0,1]; replace with your STEM / iDPC image tensor
    B, C, H, W = 1, 1, 1024, 1024
    noisy = torch.rand(B, C, H, W)

    model = S2SREDNet(in_channels=C, base_width=64, dropout_p=0.3)
    trainer = S2SREDTrainer(
        model=model,
        lam_red=0.2,
        mu_admm=1.0,
        lr=1e-4,
        device=device,
    )

    # Train S2SRED on this single sample
    x_hat, g_hat = trainer.train_single_image(
        noisy,
        num_outer_iters=10,      # increase for real runs (e.g. 20–40)
        iters_per_outer=25,      # increase to 50–100 as needed
        p_visible=0.5,
        sigma_bm3d=15.0 / 255.0,
    )

    # Optionally, Monte Carlo inference after training
    mc_out = trainer.mc_denoise(noisy, num_samples=50, p_visible=0.5)

    print("x_hat shape:", x_hat.shape)
    print("g_hat shape:", g_hat.shape)
    print("mc_out shape:", mc_out.shape)
