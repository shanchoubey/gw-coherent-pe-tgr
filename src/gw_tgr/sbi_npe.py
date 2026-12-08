"""Stage 5: SVD reduced-order strain compression and PyTorch Conditional Normalizing Flow (NPE)."""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import kstest

from gw_tgr.data import DetectorData
from gw_tgr.detector import DetectorGeometry
from gw_tgr.waveforms import generate_fd_polarizations, project_to_detector

NPE_PARAM_NAMES = ["chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance", "dt_c"]

# 5D prior box centered on GW150914-like BBH signals
NPE_PRIOR_LOW = np.array([26.0, 0.35, -0.60, 150.0, -0.015], dtype=np.float64)
NPE_PRIOR_HIGH = np.array([36.0, 1.00,  0.60, 850.0,  0.015], dtype=np.float64)


def sample_npe_prior(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Draw uniform 5D parameters (M_c, q, chi_eff, d_L, dt_c) from the NPE training prior."""
    return rng.uniform(NPE_PRIOR_LOW, NPE_PRIOR_HIGH, size=(n_samples, len(NPE_PARAM_NAMES)))


def whiten_fd_strain(
    fd_strain: np.ndarray,
    psd: np.ndarray,
    duration: float,
    mask: np.ndarray,
    window_norm: float = 1.0,
) -> np.ndarray:
    """Whiten frequency-domain strain so noise satisfies CN(0, I) over masked bins."""
    scale = np.sqrt(window_norm * duration * psd[mask] / 2.0)
    return fd_strain[mask] / scale


def generate_whitened_waveforms(
    thetas: np.ndarray,
    data_dict: dict[str, DetectorData],
    fixed_extrinsics: dict,
    f_min: float = 20.0,
    f_max: float = 512.0,
    approximant: str = "IMRPhenomD",
    randomize_phase: bool = True,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Generate noise-free whitened FD waveforms for H1 and L1 over [f_min, f_max] Hz."""
    rng = np.random.default_rng(seed)
    ifos = list(data_dict.keys())
    geoms = {ifo: DetectorGeometry(ifo) for ifo in ifos}
    freqs = data_dict[ifos[0]].freqs
    masks = {ifo: (freqs >= f_min) & (freqs <= f_max) & (data_dict[ifo].psd > 0) for ifo in ifos}
    scales = {
        ifo: np.sqrt(data_dict[ifo].duration * data_dict[ifo].psd[masks[ifo]] / 2.0)
        for ifo in ifos
    }

    n = len(thetas)
    out = {ifo: np.empty((n, int(np.sum(masks[ifo]))), dtype=np.complex64) for ifo in ifos}

    ra = float(fixed_extrinsics["ra"])
    dec = float(np.arcsin(np.clip(fixed_extrinsics["sin_dec"], -1.0, 1.0)))
    psi = float(fixed_extrinsics["psi"])
    iota = float(np.arccos(np.clip(fixed_extrinsics["cos_iota"], -1.0, 1.0)))
    t0 = float(fixed_extrinsics["geocent_time"])

    phases = rng.uniform(0.0, 2.0 * np.pi, size=n) if randomize_phase else np.zeros(n)

    for i, (mc, q, chi_eff, dl, dt_c) in enumerate(thetas):
        hp, hc = generate_fd_polarizations(
            freqs=freqs,
            chirp_mass=float(mc),
            mass_ratio=float(q),
            chi_1z=float(chi_eff),
            chi_2z=float(chi_eff),
            luminosity_distance=float(dl),
            iota=iota,
            phi_c=0.0,
            f_min=f_min,
            f_max=f_max,
            f_ref=20.0,
            approximant=approximant,
        )
        phase_fac = np.exp(-2j * phases[i])
        hp_p, hc_p = hp * phase_fac, hc * phase_fac
        t_geo = t0 + float(dt_c)

        for ifo in ifos:
            h_k = project_to_detector(
                hp_p, hc_p, freqs, geoms[ifo],
                ra=ra, dec=dec, psi=psi,
                geocent_time=t_geo, t_start=data_dict[ifo].t_start,
            )
            out[ifo][i] = (h_k[masks[ifo]] / scales[ifo]).astype(np.complex64)

    return out, masks


class SVDCompressor:
    """Per-detector Truncated SVD reduced-order basis V_K in C^(M x K)."""

    def __init__(self, k_basis: int = 128):
        self.k_basis = k_basis
        self.bases: dict[str, np.ndarray] = {}
        self.singular_values: dict[str, np.ndarray] = {}

    def fit(self, waveforms_dict: dict[str, np.ndarray]) -> None:
        for ifo, h_mat in waveforms_dict.items():
            # Full SVD on (N, M) matrix -> Vh rows are right singular vectors
            _, s, vh = np.linalg.svd(h_mat.astype(np.complex128), full_matrices=False)
            self.singular_values[ifo] = s
            k_eff = min(self.k_basis, vh.shape[0])
            self.bases[ifo] = vh[:k_eff].conj().T.astype(np.complex64)  # shape (M, K)

    def project(self, strain_dict: dict[str, np.ndarray]) -> np.ndarray:
        """Project single or batched whitened strain onto V_K and concatenate Re/Im -> real vector."""
        parts = []
        for ifo, v_k in self.bases.items():
            arr = strain_dict[ifo]
            coeffs = arr @ v_k.conj()  # (..., K) complex
            parts.append(np.concatenate([coeffs.real, coeffs.imag], axis=-1))
        return np.concatenate(parts, axis=-1).astype(np.float32)

    def reconstruction_mismatches(self, val_waveforms: dict[str, np.ndarray], k_list: list[int]) -> dict[int, np.ndarray]:
        """Compute 1 - ||V_k^H h|| / ||h|| across validation waveforms for each basis size k."""
        ifo = next(iter(self.bases.keys()))
        h = val_waveforms[ifo].astype(np.complex128)
        norms = np.linalg.norm(h, axis=1)
        v_full = self.bases[ifo].astype(np.complex128)
        proj_all = h @ v_full.conj()

        mismatches = {}
        for k in k_list:
            k_eff = min(k, proj_all.shape[1])
            proj_norms = np.linalg.norm(proj_all[:, :k_eff], axis=1)
            mismatches[k] = np.maximum(0.0, 1.0 - proj_norms / norms)
        return mismatches


class _ConditionalAffineCoupling(nn.Module):
    """Single RealNVP-style conditional affine coupling block with tanh scale stabilization."""

    def __init__(self, dim: int, context_dim: int, mask: torch.Tensor, hidden_dim: int = 128):
        super().__init__()
        self.register_buffer("mask", mask)
        self.net = nn.Sequential(
            nn.Linear(dim + context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * dim),
        )
        # Initialize near identity for stable early training
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_masked = x * self.mask
        st = self.net(torch.cat([x_masked, context], dim=-1))
        s, t = st.chunk(2, dim=-1)
        s = 2.0 * torch.tanh(s / 2.0) * (1.0 - self.mask)
        t = t * (1.0 - self.mask)
        y = x_masked + (1.0 - self.mask) * (x * torch.exp(s) + t)
        log_det = s.sum(dim=-1)
        return y, log_det

    def inverse(self, y: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        y_masked = y * self.mask
        st = self.net(torch.cat([y_masked, context], dim=-1))
        s, t = st.chunk(2, dim=-1)
        s = 2.0 * torch.tanh(s / 2.0) * (1.0 - self.mask)
        t = t * (1.0 - self.mask)
        return y_masked + (1.0 - self.mask) * ((y - t) * torch.exp(-s))


class ConditionalNormalizingFlow(nn.Module):
    """MLP SVD-embedding network + stacked Conditional Coupling Normalizing Flow for 5D GW NPE."""

    def __init__(
        self,
        theta_dim: int = 5,
        input_dim: int = 512,
        context_dim: int = 128,
        n_layers: int = 8,
        hidden_dim: int = 160,
    ):
        super().__init__()
        self.theta_dim = theta_dim
        self.embedding = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, context_dim),
            nn.SiLU(),
        )
        self.register_buffer("theta_mean", torch.zeros(theta_dim))
        self.register_buffer("theta_std", torch.ones(theta_dim))

        layers = []
        for i in range(n_layers):
            mask = torch.zeros(theta_dim)
            # Alternating binary masks ensuring every dimension transforms frequently
            if i % 2 == 0:
                mask[::2] = 1.0
            else:
                mask[1::2] = 1.0
            layers.append(_ConditionalAffineCoupling(theta_dim, context_dim, mask, hidden_dim))
        self.layers = nn.ModuleList(layers)

    def set_theta_norm(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.theta_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.theta_std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def log_prob(self, theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        z = (theta - self.theta_mean) / self.theta_std
        ctx = self.embedding(x)
        log_det_total = torch.zeros(theta.shape[0], device=theta.device)
        for layer in self.layers:
            z, ld = layer(z, ctx)
            log_det_total = log_det_total + ld
        log_base = -0.5 * (z**2 + math.log(2.0 * math.pi)).sum(dim=-1)
        return log_base + log_det_total - torch.log(self.theta_std).sum()

    @torch.no_grad()
    def sample(self, x_single: torch.Tensor, n_samples: int = 2000) -> torch.Tensor:
        """Draw n_samples posterior samples q_phi(theta | x) for a single observation x."""
        ctx = self.embedding(x_single.unsqueeze(0)).expand(n_samples, -1)
        z = torch.randn(n_samples, self.theta_dim, device=x_single.device)
        for layer in reversed(self.layers):
            z = layer.inverse(z, ctx)
        return z * self.theta_std + self.theta_mean


def train_npe_flow(
    model: ConditionalNormalizingFlow,
    thetas_train: np.ndarray,
    x_clean_train: np.ndarray,
    thetas_val: np.ndarray,
    x_clean_val: np.ndarray,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: str = "cpu",
) -> dict:
    """Train ConditionalNormalizingFlow with exact on-the-fly CN(0, I) SVD noise augmentation."""
    model.to(device)
    model.set_theta_norm(thetas_train.mean(axis=0), thetas_train.std(axis=0))

    th_tr = torch.as_tensor(thetas_train, dtype=torch.float32, device=device)
    xc_tr = torch.as_tensor(x_clean_train, dtype=torch.float32, device=device)
    th_va = torch.as_tensor(thetas_val, dtype=torch.float32, device=device)
    xc_va = torch.as_tensor(x_clean_val, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    noise_std = 1.0 / math.sqrt(2.0)  # Exact per-component std for CN(0, I)
    n_train = len(th_tr)
    train_losses, val_losses = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            th_b = th_tr[idx]
            x_noisy = xc_tr[idx] + torch.randn_like(xc_tr[idx]) * noise_std

            optimizer.zero_grad()
            loss = -model.log_prob(th_b, x_noisy).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_losses.append(epoch_loss / n_batches)

        model.eval()
        with torch.no_grad():
            x_val_noisy = xc_va + torch.randn_like(xc_va) * noise_std
            vloss = float((-model.log_prob(th_va, x_val_noisy).mean()).item())
            val_losses.append(vloss)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:3d}/{epochs} | train NLL: {train_losses[-1]:+.3f} | val NLL: {vloss:+.3f}")

    return {"train_loss": train_losses, "val_loss": val_losses}


def compute_pp_calibration(
    model: ConditionalNormalizingFlow,
    thetas_test: np.ndarray,
    x_clean_test: np.ndarray,
    n_draws: int = 2000,
    device: str = "cpu",
) -> tuple[np.ndarray, dict[str, float]]:
    """Evaluate empirical percentile ranks for P-P simulation-based calibration."""
    model.eval()
    rng = np.random.default_rng(999)
    n_test, n_dim = thetas_test.shape
    noise_std = 1.0 / math.sqrt(2.0)
    ranks = np.empty((n_test, n_dim), dtype=np.float64)

    for i in range(n_test):
        x_obs = x_clean_test[i] + rng.normal(0.0, noise_std, size=x_clean_test.shape[1]).astype(np.float32)
        x_t = torch.as_tensor(x_obs, dtype=torch.float32, device=device)
        draws = model.sample(x_t, n_samples=n_draws).cpu().numpy()
        # Empirical CDF rank of true parameter inside posterior draws
        ranks[i] = np.mean(draws <= thetas_test[i], axis=0)

    ks_pvals = {
        name: float(kstest(ranks[:, j], "uniform").pvalue)
        for j, name in enumerate(NPE_PARAM_NAMES)
    }
    return ranks, ks_pvals
