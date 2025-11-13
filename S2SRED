import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from bm3d import bm3d
from tqdm import tqdm

# -----------------------------
# Network definition (U-Net variant)
# -----------------------------
class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, nf=64):
        super(UNet, self).__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, nf, 3, padding=1), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv2d(nf, nf, 3, padding=1), nn.ReLU())
        self.dec1 = nn.Sequential(nn.Conv2d(nf, nf, 3, padding=1), nn.ReLU())
        self.out = nn.Conv2d(nf, out_ch, 3, padding=1)
    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        x3 = self.dec1(x2)
        return self.out(x3)

# -----------------------------
# Utility: Bernoulli mask generator
# -----------------------------
def bernoulli_mask(shape, p=0.5):
    return (torch.rand(shape) < p).float()

# -----------------------------
# RED functional (using BM3D)
# -----------------------------
def RED_denoise(x_np, sigma=15/255.):
    x_np = np.clip(x_np.squeeze(), 0, 1)
    denoised = bm3d(x_np, sigma_psd=sigma)
    return torch.tensor(denoised, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

# -----------------------------
# ADMM-based S2SRED training loop
# -----------------------------
def train_s2sred(model, noisy, lr=1e-4, lam=0.05, mu=0.1, epochs=2000, device='cuda'):
    model = model.to(device)
    noisy = noisy.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    
    x = noisy.clone()
    u = torch.zeros_like(noisy).to(device)
    
    for epoch in tqdm(range(epochs)):
        model.train()
        opt.zero_grad()

        mask = bernoulli_mask(noisy.shape, p=0.5).to(device)
        y = mask * noisy
        out = model(y)

        # S2S loss (masked MSE)
        loss_s2s = torch.mean(((1 - mask) * (out - noisy))**2)

        # RED update (BM3D)
        with torch.no_grad():
            x_np = (out + u).detach().cpu().numpy()
            f_x = RED_denoise(x_np)
        rho = 0.5 * torch.mean((x - f_x.to(device))**2)

        # ADMM-style objective
        loss = loss_s2s + lam * rho
        loss.backward()
        opt.step()

        # Update auxiliary variables
        x = (out + (mu * (f_x.to(device) + u))) / (1 + mu)
        u = u + out - x

        if epoch % 500 == 0:
            print(f"Epoch [{epoch}/{epochs}] | Loss: {loss.item():.6f}")
    
    return x.clamp(0, 1)

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    import cv2
    from skimage import img_as_float32

    noisy_img = img_as_float32(cv2.imread("noisy_STEM.png", cv2.IMREAD_GRAYSCALE))
    noisy_tensor = torch.tensor(noisy_img).unsqueeze(0).unsqueeze(0)
    model = UNet()

    denoised = train_s2sred(model, noisy_tensor, epochs=1000)
    out_img = denoised.squeeze().detach().cpu().numpy()
    cv2.imwrite("denoised_S2SRED.png", (out_img * 255).astype(np.uint8))
