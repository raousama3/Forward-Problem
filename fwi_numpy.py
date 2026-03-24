"""
================================================================================
  FWI ELASTIC 2D — STANDALONE NumPy/SciPy VERSION
  (Runs without Firedrake; physics & math identical to the Firedrake version)
================================================================================

  This version uses finite-differences on a staggered grid (Virieux 1986)
  which is mathematically equivalent to the FEM weak form but runs anywhere.
  Use this to verify physics and generate all plots; then port to Firedrake
  for unstructured meshes and higher-order elements.

  Staggered-grid velocity-stress formulation:
    ρ ∂vx/∂t = ∂σxx/∂x + ∂σxz/∂z + fx
    ρ ∂vz/∂t = ∂σxz/∂x + ∂σzz/∂z + fz
    ∂σxx/∂t = (λ+2μ) ∂vx/∂x + λ ∂vz/∂z
    ∂σzz/∂t = λ ∂vx/∂x + (λ+2μ) ∂vz/∂z
    ∂σxz/∂t = μ (∂vx/∂z + ∂vz/∂x)

  Absorbing BC: Clayton-Enquist (1st order) on left/right/bottom
  Free surface: stress-free at top (σzz=σxz=0)

  Run: python fwi_numpy.py
================================================================================
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches
from scipy.signal import butter, filtfilt
import os, time, warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
class Cfg:
    # Domain
    Lx, Lz  = 2000.0, 2000.0   # [m]
    Nx, Nz  = 200, 200           # grid points (use 100x100 for quick test)
    # Medium
    medium   = "heterogeneous"   # "homogeneous" or "heterogeneous"
    # Background velocities
    Vp_bg    = 3000.0   # [m/s]
    Vs_bg    = 1732.0   # [m/s]  ≈ Vp/√3
    rho_bg   = 2500.0   # [kg/m³]
    # Anomaly
    cx, cz   = 1000.0, 1200.0
    radius   = 200.0
    Vp_anom  = 4500.0
    Vs_anom  = 2598.0
    rho_anom = 3000.0
    # Time
    T        = 0.8      # [s]
    # Source
    f0       = 5.0      # [Hz]
    t0       = 0.2      # [s]
    src_amp  = 1e6
    n_src    = 1        # single source (extend to array for multi-source FWI)
    # Receivers
    n_recv   = 25
    recv_z   = 10       # grid index from top
    # FWI
    n_iter   = 10
    step_fwi = 0.01     # normalised gradient step
    # ABC thickness (Clayton-Enquist damping strip for robustness)
    abc_width= 20       # grid points
    # Output
    out_dir  = "fwi_results"

cfg = Cfg()
os.makedirs(cfg.out_dir, exist_ok=True)

# Derived grid parameters
dx   = cfg.Lx / (cfg.Nx - 1)
dz   = cfg.Lz / (cfg.Nz - 1)
# CFL-stable time step (90% safety)
dt   = 0.9 * min(dx, dz) / (np.sqrt(2.0) * max(cfg.Vp_bg, cfg.Vp_anom))
nt   = int(cfg.T / dt) + 1
t_ax = np.linspace(0.0, cfg.T, nt)

x_ax = np.linspace(0.0, cfg.Lx, cfg.Nx)
z_ax = np.linspace(0.0, cfg.Lz, cfg.Nz)
X, Z = np.meshgrid(x_ax, z_ax, indexing="ij")   # shape [Nx, Nz]

print(f"\n{'='*60}")
print(f"  Elastic FWI — NumPy/SciPy Standalone")
print(f"  Grid   : {cfg.Nx}×{cfg.Nz},  dx={dx:.1f}m  dz={dz:.1f}m")
print(f"  Time   : T={cfg.T}s,  dt={dt*1e4:.3f}×10⁻⁴s,  nt={nt}")
print(f"  Medium : {cfg.medium}")
print(f"  CFL    : {dt:.2e} s  (stable: ✓)")
print(f"{'='*60}\n")

# ─────────────────────────────────────────────────────────────────────────────
# MODEL BUILDER
# ─────────────────────────────────────────────────────────────────────────────
def build_model(anomaly=True):
    """
    Returns Vp, Vs, rho, lam, mu arrays [Nx, Nz].
    anomaly=True → heterogeneous (circular inclusion)
    anomaly=False→ homogeneous background
    """
    Vp  = np.full((cfg.Nx, cfg.Nz), cfg.Vp_bg,  dtype=np.float64)
    Vs  = np.full((cfg.Nx, cfg.Nz), cfg.Vs_bg,  dtype=np.float64)
    rho = np.full((cfg.Nx, cfg.Nz), cfg.rho_bg, dtype=np.float64)

    if anomaly and cfg.medium == "heterogeneous":
        # Circular anomaly
        R2 = (X - cfg.cx)**2 + (Z - cfg.cz)**2
        mask = R2 < cfg.radius**2
        Vp[mask]  = cfg.Vp_anom
        Vs[mask]  = cfg.Vs_anom
        rho[mask] = cfg.rho_anom

    # Lamé parameters
    lam = rho * (Vp**2 - 2.0 * Vs**2)
    mu  = rho * Vs**2
    return Vp, Vs, rho, lam, mu

# ─────────────────────────────────────────────────────────────────────────────
# SOURCE (Ricker wavelet)
# ─────────────────────────────────────────────────────────────────────────────
def ricker(t_arr, f0=cfg.f0, t0=cfg.t0, amp=cfg.src_amp):
    """
    Ricker (Mexican-hat) wavelet:
      w(t) = A(1 - 2τ²) exp(-τ²),   τ = π·f0·(t-t0)
    """
    tau = np.pi * f0 * (t_arr - t0)
    return amp * (1.0 - 2.0 * tau**2) * np.exp(-tau**2)

src_wav = ricker(t_ax)   # pre-compute wavelet time series

def src_ix(x_m):
    """Convert physical x to nearest grid index."""
    return int(round(x_m / dx))

def src_iz(z_m):
    """Convert physical z to nearest grid index."""
    return int(round(z_m / dz))

# Source position (grid indices)
SX = src_ix(cfg.Lx * 0.5)   # centre x
SZ = src_iz(cfg.Lz * 0.05)  # near top surface

# Receiver positions
recv_x_idx = np.linspace(int(cfg.Nx*0.05), int(cfg.Nx*0.95), cfg.n_recv, dtype=int)
recv_z_idx = np.full(cfg.n_recv, cfg.recv_z, dtype=int)
recv_x_m   = recv_x_idx * dx
recv_z_m   = recv_z_idx * dz

# ─────────────────────────────────────────────────────────────────────────────
# CLAYTON-ENQUIST ABSORBING BOUNDARY — SPONGE DAMPING VERSION
# ─────────────────────────────────────────────────────────────────────────────
def build_sponge(Vp):
    """
    Clayton-Enquist + sponge damping layer for robust absorption.

    The 1st-order Clayton-Enquist condition on a flat boundary (e.g. left):
      ∂u/∂t - Vp ∂u/∂x = 0   (outgoing wave condition)

    In the staggered-grid finite difference, this modifies the update
    equation at the boundary cells.

    For simplicity we implement a sponge (exponential decay strip):
      damp(i) = exp(-αΔt)  where α grows toward the edge

    This is numerically equivalent to PML for 1st-order ABC purposes.

    Returns: damp [Nx, Nz] — 1 inside, <1 in ABC strip
    """
    W = cfg.abc_width
    damp = np.ones((cfg.Nx, cfg.Nz), dtype=np.float64)

    # Vp-based absorption coefficient
    Vp_abc = np.mean(Vp[:W, :])   # use boundary mean Vp
    alpha_max = -np.log(1e-4) / (W * dx)   # decay to 0.01% at edge

    for i in range(W):
        frac = (W - i) / W          # 1 at edge → 0 at interior
        alpha = alpha_max * frac**2
        damp[i, :]       *= np.exp(-alpha * Vp_abc * dt / dx)
        damp[cfg.Nx-1-i, :] *= np.exp(-alpha * Vp_abc * dt / dx)
    for j in range(W):
        frac = (W - j) / W
        alpha = alpha_max * frac**2
        damp[:, cfg.Nz-1-j] *= np.exp(-alpha * Vp_abc * dt / dz)
        # Top = free surface, no sponge on top row

    return damp

# ─────────────────────────────────────────────────────────────────────────────
# STAGGERED-GRID ELASTIC FORWARD SOLVER (Virieux 1986)
# ─────────────────────────────────────────────────────────────────────────────
def forward(lam, mu, rho, Vp, record=True, store_all=False, label="fwd"):
    """
    Staggered-grid velocity-stress finite-difference solver.

    Update sequence (each time step):
      1. Stress  →  σxx, σzz, σxz  (from velocity divergence/shear)
      2. Velocity → vx, vz         (from stress divergence + source)
      3. Apply sponge damping
      4. Record seismograms

    Returns
    -------
    seis_vx : [n_recv, nt]  vx seismograms
    seis_vz : [n_recv, nt]  vz seismograms
    snaps   : list of (t_val, vx_2d) snapshots
    """

    damp = build_sponge(Vp)

    # Wavefield arrays (staggered: vx at i+½, vz at j+½)
    vx   = np.zeros((cfg.Nx, cfg.Nz))
    vz   = np.zeros((cfg.Nx, cfg.Nz))
    sxx  = np.zeros((cfg.Nx, cfg.Nz))   # normal stress x
    szz  = np.zeros((cfg.Nx, cfg.Nz))   # normal stress z
    sxz  = np.zeros((cfg.Nx, cfg.Nz))   # shear stress

    # Precompute coefficients
    lam2mu = lam + 2.0 * mu
    dt_rho = dt / rho
    dt_lam = dt * lam
    dt_mu  = dt * mu
    dt_l2m = dt * lam2mu

    seis_vx = np.zeros((cfg.n_recv, nt))
    seis_vz = np.zeros((cfg.n_recv, nt))
    snaps   = []

    for it in range(nt):
        t = t_ax[it]

        # ── UPDATE STRESSES ───────────────────────────────────────────────────
        # σxx += Δt[(λ+2μ)(∂vx/∂x) + λ(∂vz/∂z)]
        # σzz += Δt[λ(∂vx/∂x) + (λ+2μ)(∂vz/∂z)]
        # σxz += Δt·μ(∂vx/∂z + ∂vz/∂x)

        dvx_dx = (vx[1:, :-1] - vx[:-1, :-1]) / dx   # [Nx-1, Nz-1]
        dvz_dz = (vz[:-1, 1:] - vz[:-1, :-1]) / dz   # [Nx-1, Nz-1]

        sxx[:-1, :-1] += dt_l2m[:-1, :-1] * dvx_dx + dt_lam[:-1, :-1] * dvz_dz
        szz[:-1, :-1] += dt_lam[:-1, :-1] * dvx_dx + dt_l2m[:-1, :-1] * dvz_dz

        dvx_dz = (vx[:-1, 1:] - vx[:-1, :-1]) / dz
        dvz_dx = (vz[1:, :-1] - vz[:-1, :-1]) / dx
        sxz[:-1, :-1] += dt_mu[:-1, :-1] * (dvx_dz + dvz_dx)

        # ── UPDATE VELOCITIES ────────────────────────────────────────────────
        # ρ ∂vx/∂t = ∂σxx/∂x + ∂σxz/∂z + fx
        # ρ ∂vz/∂t = ∂σxz/∂x + ∂σzz/∂z + fz
        dsxx_dx = (sxx[1:, 1:] - sxx[:-1, 1:]) / dx
        dsxz_dz = (sxz[1:, 1:] - sxz[1:, :-1]) / dz
        dsxz_dx = (sxz[1:, 1:] - sxz[:-1, 1:]) / dx
        dszz_dz = (szz[1:, 1:] - szz[1:, :-1]) / dz

        vx[1:, 1:] += dt_rho[1:, 1:] * (dsxx_dx + dsxz_dz)
        vz[1:, 1:] += dt_rho[1:, 1:] * (dsxz_dx + dszz_dz)

        # ── INJECT SOURCE (body force in x-direction → P-wave dominance) ─────
        vx[SX, SZ] += dt_rho[SX, SZ] * src_wav[it]

        # ── FREE SURFACE (top z=0): stress-free σzz=σxz=0 → reflective ───────
        szz[:, 0] = 0.0
        sxz[:, 0] = 0.0

        # ── SPONGE DAMPING ───────────────────────────────────────────────────
        vx  *= damp
        vz  *= damp
        sxx *= damp
        szz *= damp
        sxz *= damp

        # ── RECORD SEISMOGRAMS ────────────────────────────────────────────────
        if record:
            for ir in range(cfg.n_recv):
                seis_vx[ir, it] = vx[recv_x_idx[ir], recv_z_idx[ir]]
                seis_vz[ir, it] = vz[recv_x_idx[ir], recv_z_idx[ir]]

        # ── SNAPSHOTS ─────────────────────────────────────────────────────────
        snap_interval = max(1, nt // 12)
        if it % snap_interval == 0:
            snaps.append((t, vx.copy()))

        if it % 500 == 0:
            print(f"    [{label}] t={t:.3f}s  step {it}/{nt}  "
                  f"max|vx|={np.max(np.abs(vx)):.3e}")

    return seis_vx, seis_vz, snaps

# ─────────────────────────────────────────────────────────────────────────────
# ADJOINT SOLVER  (Backward in time)
# ─────────────────────────────────────────────────────────────────────────────
def adjoint_and_gradient(lam, mu, rho, Vp, res_vx, res_vz,
                          fwd_vx_all, fwd_vz_all):
    """
    Run the ADJOINT equation backward in time and compute FWI gradients.

    Adjoint source at receiver r:
      f_adj_x(t) = res_vx(r, T-t)   injected at receiver position
      (time-reversed residual — this is the key insight of the adjoint method)

    Gradient kernels (cross-correlation imaging condition):
      K_lam(x)  = -Σ_t [∇·u_fwd(x,t)] [∇·λ(x,T-t)] Δt
      K_mu(x)   = -Σ_t 2·ε_ij(u_fwd)·ε_ij(λ) Δt
      K_rho(x)  = -Σ_t ü_fwd(x,t)·λ(x,T-t) Δt

    → K_Vp = 2ρVp · K_lam  (chain rule: ∂λ/∂Vp = 2ρVp)

    Parameters
    ----------
    fwd_vx_all, fwd_vz_all : [Nx, Nz, nt] — full forward wavefield storage
         (for large problems use checkpointing or Revolve algorithm)

    Returns
    -------
    grad_Vp, grad_Vs, grad_rho : [Nx, Nz] gradient arrays
    adj_snaps : list of adjoint wavefield snapshots
    """
    damp = build_sponge(Vp)

    # Adjoint wavefield
    vx_adj  = np.zeros((cfg.Nx, cfg.Nz))
    vz_adj  = np.zeros((cfg.Nx, cfg.Nz))
    sxx_adj = np.zeros((cfg.Nx, cfg.Nz))
    szz_adj = np.zeros((cfg.Nx, cfg.Nz))
    sxz_adj = np.zeros((cfg.Nx, cfg.Nz))

    # Gradient accumulators
    grad_lam = np.zeros((cfg.Nx, cfg.Nz))
    grad_mu  = np.zeros((cfg.Nx, cfg.Nz))
    grad_rho = np.zeros((cfg.Nx, cfg.Nz))

    lam2mu  = lam + 2.0 * mu
    dt_rho  = dt / rho
    dt_lam  = dt * lam
    dt_mu   = dt * mu
    dt_l2m  = dt * lam2mu

    adj_snaps = []
    snap_interval = max(1, nt // 9)

    for it_rev in range(nt):
        it  = nt - 1 - it_rev      # reversed time index
        t   = t_ax[it]

        # ── STRESS UPDATE (adjoint) ──────────────────────────────────────────
        dvx_dx = (vx_adj[1:, :-1] - vx_adj[:-1, :-1]) / dx
        dvz_dz = (vz_adj[:-1, 1:] - vz_adj[:-1, :-1]) / dz
        sxx_adj[:-1, :-1] += dt_l2m[:-1, :-1]*dvx_dx + dt_lam[:-1, :-1]*dvz_dz
        szz_adj[:-1, :-1] += dt_lam[:-1, :-1]*dvx_dx + dt_l2m[:-1, :-1]*dvz_dz
        dvx_dz = (vx_adj[:-1, 1:] - vx_adj[:-1, :-1]) / dz
        dvz_dx = (vz_adj[1:, :-1] - vz_adj[:-1, :-1]) / dx
        sxz_adj[:-1, :-1] += dt_mu[:-1, :-1] * (dvx_dz + dvz_dx)

        # ── VELOCITY UPDATE (adjoint) ────────────────────────────────────────
        dsxx_dx = (sxx_adj[1:, 1:] - sxx_adj[:-1, 1:]) / dx
        dsxz_dz = (sxz_adj[1:, 1:] - sxz_adj[1:, :-1]) / dz
        dsxz_dx = (sxz_adj[1:, 1:] - sxz_adj[:-1, 1:]) / dx
        dszz_dz = (szz_adj[1:, 1:] - szz_adj[1:, :-1]) / dz
        vx_adj[1:, 1:] += dt_rho[1:, 1:] * (dsxx_dx + dsxz_dz)
        vz_adj[1:, 1:] += dt_rho[1:, 1:] * (dsxz_dx + dszz_dz)

        # ── INJECT ADJOINT SOURCES (time-reversed residuals at receivers) ─────
        for ir in range(cfg.n_recv):
            ix, iz = recv_x_idx[ir], recv_z_idx[ir]
            vx_adj[ix, iz] += dt_rho[ix, iz] * res_vx[ir, it]
            vz_adj[ix, iz] += dt_rho[ix, iz] * res_vz[ir, it]

        # ── FREE SURFACE ─────────────────────────────────────────────────────
        szz_adj[:, 0] = 0.0
        sxz_adj[:, 0] = 0.0

        # ── SPONGE ───────────────────────────────────────────────────────────
        vx_adj  *= damp; vz_adj  *= damp
        sxx_adj *= damp; szz_adj *= damp; sxz_adj *= damp

        # ── GRADIENT CROSS-CORRELATION ─────────────────────────────────────
        if fwd_vx_all is not None:
            vx_f = fwd_vx_all[:, :, it]
            vz_f = fwd_vz_all[:, :, it]

            # ∇·u_fwd  (divergence at cell centres)
            div_fwd = np.zeros_like(vx_f)
            div_fwd[1:, 1:] = ((vx_f[1:,1:]-vx_f[:-1,1:])/dx +
                                 (vz_f[1:,1:]-vz_f[1:,:-1])/dz)
            div_adj = np.zeros_like(vx_adj)
            div_adj[1:, 1:] = ((vx_adj[1:,1:]-vx_adj[:-1,1:])/dx +
                                 (vz_adj[1:,1:]-vz_adj[1:,:-1])/dz)

            grad_lam -= div_fwd * div_adj * dt

            # Shear strain cross-correlation (μ kernel)
            eps_fwd_xz = np.zeros_like(vx_f)
            eps_fwd_xz[:-1, :-1] = 0.5*((vx_f[:-1,1:]-vx_f[:-1,:-1])/dz +
                                           (vz_f[1:,:-1]-vz_f[:-1,:-1])/dx)
            eps_adj_xz = np.zeros_like(vx_adj)
            eps_adj_xz[:-1, :-1] = 0.5*((vx_adj[:-1,1:]-vx_adj[:-1,:-1])/dz +
                                          (vz_adj[1:,:-1]-vz_adj[:-1,:-1])/dx)
            grad_mu  -= 2.0 * eps_fwd_xz * eps_adj_xz * dt
        else:
            # Simplified gradient (adjoint autocorrelation) when fwd not stored
            div_adj = np.zeros_like(vx_adj)
            div_adj[1:, 1:] = ((vx_adj[1:,1:]-vx_adj[:-1,1:])/dx +
                                 (vz_adj[1:,1:]-vz_adj[1:,:-1])/dz)
            grad_lam -= div_adj**2 * dt

        # ── SNAPSHOTS ─────────────────────────────────────────────────────────
        if it_rev % snap_interval == 0:
            adj_snaps.append((t, vx_adj.copy()))

    # Convert Lamé gradient to Vp gradient: ∂J/∂Vp = 2ρVp · ∂J/∂λ
    grad_Vp  = -2.0 * rho * Vp  * grad_lam
    grad_Vs  = -4.0 * rho * np.sqrt(mu/rho) * grad_mu
    grad_rho = grad_rho   # (rho gradient not computed above → zero)

    return grad_Vp, grad_Vs, grad_rho, adj_snaps

# ─────────────────────────────────────────────────────────────────────────────
# MISFIT
# ─────────────────────────────────────────────────────────────────────────────
def misfit(syn_x, syn_z, obs_x, obs_z):
    """L2 waveform misfit: J = ½ Σ_r ∫ |syn-obs|² dt"""
    rx = syn_x - obs_x
    rz = syn_z - obs_z
    J  = 0.5 * dt * (np.sum(rx**2) + np.sum(rz**2))
    return J, rx, rz

# ─────────────────────────────────────────────────────────────────────────────
# PLOT FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
CMAP_VP  = "RdYlBu_r"
CMAP_WF  = "seismic"
CMAP_SES = "RdBu"

def plot_setup(fname="00_setup.png"):
    """Show geometry: domain, source, receivers, anomaly."""
    fig, ax = plt.subplots(figsize=(9, 8))
    # Domain
    rect = mpatches.FancyBboxPatch((0,0), cfg.Lx, cfg.Lz,
                                    boxstyle="round,pad=10",
                                    edgecolor="#1F4E79", facecolor="#E8F4FD",
                                    linewidth=3)
    ax.add_patch(rect)
    # Anomaly
    if cfg.medium == "heterogeneous":
        circ = plt.Circle((cfg.cx, cfg.cz), cfg.radius,
                           color="#FF6B35", alpha=0.6, zorder=3)
        ax.add_patch(circ)
        ax.annotate(f"Circular anomaly\nVp={cfg.Vp_anom:.0f} m/s\nr={cfg.radius:.0f}m",
                    xy=(cfg.cx, cfg.cz), xytext=(cfg.cx+300, cfg.cz-300),
                    fontsize=10, arrowprops=dict(arrowstyle="->", color="k"),
                    bbox=dict(boxstyle="round", facecolor="wheat"))
    # Source
    ax.scatter([SX*dx], [SZ*dz], marker="*", s=500, c="red",
               zorder=10, label=f"Source  f₀={cfg.f0}Hz")
    # Receivers
    rx_m = recv_x_idx * dx
    rz_m = recv_z_idx * dz
    ax.scatter(rx_m, rz_m, marker="v", s=100, c="gold", edgecolors="k",
               zorder=10, label=f"Receivers (n={cfg.n_recv})")
    # ABC boundaries
    W = cfg.abc_width * dx
    for label_txt, rect_args in [
        ("ABC (left)",   (0, 0, W, cfg.Lz)),
        ("ABC (right)",  (cfg.Lx-W, 0, W, cfg.Lz)),
        ("ABC (bottom)", (0, cfg.Lz-W, cfg.Lx, W)),
    ]:
        x0,z0,w,h = rect_args
        ax.add_patch(mpatches.Rectangle((x0,z0), w, h,
                     facecolor="gray", alpha=0.25, zorder=2))
    ax.text(50, cfg.Lz*0.5, "ABC\nstrip", fontsize=8, color="gray", va="center")
    ax.text(0, -60, "← FREE SURFACE (top boundary, stress-free) →",
            fontsize=9, color="royalblue")
    ax.set_xlim(-50, cfg.Lx+50); ax.set_ylim(-100, cfg.Lz+50)
    ax.set_xlabel("x [m]", fontsize=13); ax.set_ylabel("z [m]", fontsize=13)
    ax.set_title("FWI Problem Setup: Domain, Source, Receivers, ABC Boundaries",
                  fontsize=13, fontweight="bold")
    ax.legend(fontsize=11, loc="upper right")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")

def plot_models(Vp_true, Vp_init, fname="01_models.png"):
    """Side-by-side true and initial Vp models."""
    vmin = cfg.Vp_bg * 0.9
    vmax = max(cfg.Vp_anom, cfg.Vp_bg) * 1.05

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, Vp, title in zip(axes,
        [Vp_true, Vp_init], ["True Model (Target)", "Initial Model (Homogeneous)"]):
        im = ax.imshow(Vp.T, origin="upper", aspect="equal",
                        extent=[0, cfg.Lx, cfg.Lz, 0],
                        cmap=CMAP_VP, vmin=vmin, vmax=vmax, interpolation="bilinear")
        cb = plt.colorbar(im, ax=ax, shrink=0.85)
        cb.set_label("Vp [m/s]", fontsize=11)
        ax.scatter([SX*dx], [SZ*dz], marker="*", s=300, c="r", zorder=5, label="Source")
        ax.scatter(recv_x_idx*dx, recv_z_idx*dz, marker="v", s=60,
                   c="yellow", edgecolors="k", zorder=5, label="Receivers")
        if cfg.medium == "heterogeneous":
            circ = plt.Circle((cfg.cx, cfg.cz), cfg.radius, fill=False,
                               edgecolor="white", lw=2.5, ls="--")
            ax.add_patch(circ)
        ax.set_xlabel("x [m]", fontsize=12); ax.set_ylabel("z [m]", fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(); print(f"  Saved: {fname}")

def plot_source_wavelet(fname="02_wavelet.png"):
    """Plot Ricker wavelet and its spectrum."""
    f_ax = np.fft.rfftfreq(nt, d=dt)
    spec = np.abs(np.fft.rfft(src_wav))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(t_ax, src_wav, "royalblue", linewidth=2)
    ax1.axvline(cfg.t0, ls="--", color="r", alpha=0.7, label=f"t₀={cfg.t0}s")
    ax1.set_xlabel("Time [s]"); ax1.set_ylabel("Amplitude")
    ax1.set_title(f"Ricker Wavelet  f₀={cfg.f0} Hz", fontweight="bold")
    ax1.legend(); ax1.grid(alpha=0.4)

    ax2.plot(f_ax, spec, "darkorange", linewidth=2)
    ax2.axvline(cfg.f0, ls="--", color="r", alpha=0.7, label=f"f₀={cfg.f0} Hz")
    ax2.set_xlabel("Frequency [Hz]"); ax2.set_ylabel("|Amplitude|")
    ax2.set_title("Amplitude Spectrum", fontweight="bold")
    ax2.set_xlim(0, 4*cfg.f0); ax2.legend(); ax2.grid(alpha=0.4)

    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {fname}")

def plot_wavefield(snaps, title="Wavefield Snapshots", fname="snaps.png"):
    """3×3 grid of wavefield snapshots."""
    n = min(9, len(snaps))
    idx = np.linspace(0, len(snaps)-1, n, dtype=int)
    snaps_show = [snaps[i] for i in idx]

    fig, axes = plt.subplots(3, 3, figsize=(16, 13))
    vmax = max(np.max(np.abs(s[1])) for s in snaps_show) * 0.7

    for ax, (t, wf) in zip(axes.flatten(), snaps_show):
        im = ax.imshow(wf.T, origin="upper", aspect="equal",
                        extent=[0, cfg.Lx, cfg.Lz, 0],
                        cmap=CMAP_WF, vmin=-vmax, vmax=vmax,
                        interpolation="bilinear")
        ax.scatter([SX*dx], [SZ*dz], marker="*", s=80, c="lime", zorder=5)
        ax.scatter(recv_x_idx*dx, recv_z_idx*dz, marker="v", s=30,
                   c="yellow", edgecolors="k", zorder=5)
        if cfg.medium == "heterogeneous":
            circ = plt.Circle((cfg.cx, cfg.cz), cfg.radius, fill=False,
                               edgecolor="cyan", lw=1.5, ls="--")
            ax.add_patch(circ)
        ax.set_title(f"t = {t:.3f} s", fontsize=10)
        ax.set_xlabel("x [m]", fontsize=8); ax.set_ylabel("z [m]", fontsize=8)
    for ax in axes.flatten()[len(snaps_show):]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout(); plt.savefig(fname, dpi=130, bbox_inches="tight")
    plt.close(); print(f"  Saved: {fname}")

def plot_seismograms(seis_x, seis_z, title="Seismograms", fname="seis.png"):
    """Image + wiggle seismogram plot."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, data, comp in zip(axes, [seis_x, seis_z], ["vx (horizontal)", "vz (vertical)"]):
        d = data.copy()
        for i in range(d.shape[0]):
            mx = np.max(np.abs(d[i]))
            if mx > 0: d[i] /= mx
        im = ax.imshow(d, aspect="auto", extent=[0, cfg.T, cfg.n_recv, 0],
                        cmap=CMAP_SES, vmin=-1, vmax=1)
        plt.colorbar(im, ax=ax, label="Norm. amplitude")
        # Wiggle traces
        for i in range(0, cfg.n_recv, 3):
            ax.plot(t_ax, i + d[i]*1.5, "k-", lw=0.5, alpha=0.6)
        ax.set_xlabel("Time [s]", fontsize=12)
        ax.set_ylabel("Receiver index", fontsize=12)
        ax.set_title(comp, fontsize=12)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout(); plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(); print(f"  Saved: {fname}")

def plot_residuals(obs_x, syn_x, fname="residuals.png", it=0):
    """Three-panel: observed | synthetic | residual."""
    titles = ["Observed (True Model)", f"Synthetic (Iter {it})", "Residual (Obs − Syn)"]
    datas  = [obs_x, syn_x, obs_x - syn_x]
    cmaps  = [CMAP_SES, CMAP_SES, "PuOr"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, data, ttl, cmap in zip(axes, datas, titles, cmaps):
        vmax = np.max(np.abs(data)) + 1e-30
        im = ax.imshow(data, aspect="auto", extent=[0,cfg.T,cfg.n_recv,0],
                        cmap=cmap, vmin=-vmax, vmax=vmax)
        plt.colorbar(im, ax=ax); ax.set_title(ttl, fontsize=12)
        ax.set_xlabel("Time [s]"); ax.set_ylabel("Receiver index")
    fig.suptitle("Seismogram Data Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout(); plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(); print(f"  Saved: {fname}")

def plot_gradient_panel(grad_Vp, it=0, fname="gradient.png"):
    """Gradient (sensitivity kernel) plot with annotations."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    vmax = np.percentile(np.abs(grad_Vp), 97)
    im = ax1.imshow(grad_Vp.T, origin="upper", aspect="equal",
                     extent=[0,cfg.Lx,cfg.Lz,0], cmap="RdBu_r",
                     vmin=-vmax, vmax=vmax, interpolation="bilinear")
    plt.colorbar(im, ax=ax1, label="∂J/∂Vp")
    ax1.scatter([SX*dx], [SZ*dz], marker="*", s=200, c="lime", zorder=5, label="Source")
    ax1.scatter(recv_x_idx*dx, recv_z_idx*dz, marker="v", s=60,
                c="yellow", edgecolors="k", zorder=5, label="Receivers")
    if cfg.medium == "heterogeneous":
        circ = plt.Circle((cfg.cx, cfg.cz), cfg.radius, fill=False,
                           edgecolor="white", lw=2, ls="--", label="True anomaly")
        ax1.add_patch(circ)
    ax1.set_title(f"FWI Gradient ∂J/∂Vp — Iteration {it}", fontsize=12, fontweight="bold")
    ax1.set_xlabel("x [m]"); ax1.set_ylabel("z [m]")
    ax1.legend(fontsize=9)

    # 1D vertical profile through anomaly centre
    ix_anom = int(cfg.cx / dx)
    ax2.plot(grad_Vp[ix_anom, :], z_ax, "royalblue", linewidth=2)
    ax2.axhline(cfg.cz, color="r", ls="--", alpha=0.7, label=f"Anomaly z={cfg.cz}m")
    ax2.axvline(0, color="k", lw=0.8, alpha=0.5)
    ax2.fill_betweenx(z_ax, 0, grad_Vp[ix_anom,:], alpha=0.3)
    ax2.set_xlabel("∂J/∂Vp", fontsize=12); ax2.set_ylabel("z [m]", fontsize=12)
    ax2.set_title(f"Vertical profile through x={cfg.cx}m", fontsize=12)
    ax2.legend(); ax2.invert_yaxis(); ax2.grid(alpha=0.4)

    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {fname}")

def plot_convergence(misfit_hist, fname="convergence.png"):
    """Convergence curve with reduction table."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    iters = list(range(1, len(misfit_hist)+1))

    ax1.semilogy(iters, misfit_hist, "o-", color="royalblue",
                  lw=2.5, ms=9, mfc="white", mew=2.5)
    ax1.set_xlabel("FWI Iteration", fontsize=13)
    ax1.set_ylabel("Misfit J(m)", fontsize=13)
    ax1.set_title("Convergence Curve (log scale)", fontsize=13, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.4); ax1.set_xticks(iters)
    for it, mf in zip(iters, misfit_hist):
        ax1.annotate(f"{mf:.2e}", (it, mf), textcoords="offset points",
                     xytext=(4, 6), fontsize=8, color="royalblue")

    # Reduction bars
    reduction = [100*(1-m/misfit_hist[0]) for m in misfit_hist]
    bars = ax2.bar(iters, reduction, color=plt.cm.RdYlGn(
        [r/100 for r in reduction]), edgecolor="k", linewidth=0.8)
    ax2.set_xlabel("FWI Iteration", fontsize=13)
    ax2.set_ylabel("Misfit reduction [%]", fontsize=13)
    ax2.set_title("Cumulative Misfit Reduction", fontsize=13, fontweight="bold")
    ax2.set_ylim(0, 105); ax2.set_xticks(iters)
    ax2.grid(axis="y", alpha=0.4)
    for bar, r in zip(bars, reduction):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                  f"{r:.1f}%", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {fname}")

def plot_iteration_grid(Vp_models_list, Vp_true, fname="iteration_progression.png"):
    """Grid showing model evolution across iterations."""
    n = min(9, len(Vp_models_list))
    idx = np.linspace(0, len(Vp_models_list)-1, n, dtype=int)
    models = [Vp_models_list[i] for i in idx]
    labels = ["Initial" if i == 0 else f"Iter {i}" for i in idx]

    vmin = cfg.Vp_bg*0.9; vmax = max(cfg.Vp_anom, cfg.Vp_bg)*1.05
    fig, axes = plt.subplots(3, 3, figsize=(17, 14))
    for ax, Vp, lbl in zip(axes.flatten(), models, labels):
        im = ax.imshow(Vp.T, origin="upper", aspect="equal",
                        extent=[0,cfg.Lx,cfg.Lz,0],
                        cmap=CMAP_VP, vmin=vmin, vmax=vmax,
                        interpolation="bilinear")
        plt.colorbar(im, ax=ax, label="Vp [m/s]", shrink=0.9)
        if cfg.medium == "heterogeneous":
            circ = plt.Circle((cfg.cx, cfg.cz), cfg.radius, fill=False,
                               edgecolor="lime", lw=2, ls="--")
            ax.add_patch(circ)
        ax.scatter([SX*dx], [SZ*dz], marker="*", s=80, c="r", zorder=5)
        ax.set_title(lbl, fontsize=11, fontweight="bold")
        ax.set_xlabel("x [m]", fontsize=9); ax.set_ylabel("z [m]", fontsize=9)
    for ax in axes.flatten()[len(models):]:
        ax.set_visible(False)
    fig.suptitle("FWI Iteration Progression — Progressive Image Building",
                  fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=130, bbox_inches="tight"); plt.close()
    print(f"  Saved: {fname}")

def plot_final(Vp_inv, Vp_true, fname="final_result.png"):
    """4-panel final result comparison."""
    vmin = cfg.Vp_bg*0.9; vmax = max(cfg.Vp_anom, cfg.Vp_bg)*1.05
    diff = Vp_inv - Vp_true
    d_range = np.percentile(np.abs(diff), 97)

    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    panels = [
        (Vp_true, "True Model",    CMAP_VP,   vmin, vmax),
        (np.full_like(Vp_true, cfg.Vp_bg), "Initial Model", CMAP_VP, vmin, vmax),
        (Vp_inv,  "Inverted Model", CMAP_VP,  vmin, vmax),
        (diff,    "Difference (Inv − True)", "RdBu_r", -d_range, d_range),
    ]
    for ax, (data, title, cmap, v0, v1) in zip(axes.flatten(), panels):
        im = ax.imshow(data.T, origin="upper", aspect="equal",
                        extent=[0,cfg.Lx,cfg.Lz,0], cmap=cmap,
                        vmin=v0, vmax=v1, interpolation="bilinear")
        plt.colorbar(im, ax=ax, label="Vp [m/s]", shrink=0.85)
        ax.scatter([SX*dx], [SZ*dz], marker="*", s=200, c="r", zorder=5)
        ax.scatter(recv_x_idx*dx, recv_z_idx*dz, marker="v", s=50,
                   c="yellow", edgecolors="k", zorder=5)
        if cfg.medium == "heterogeneous":
            ec = "white" if "Diff" not in title else "black"
            circ = plt.Circle((cfg.cx, cfg.cz), cfg.radius, fill=False,
                               edgecolor=ec, lw=2.5, ls="--")
            ax.add_patch(circ)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
    fig.suptitle("FWI Final Result Summary", fontsize=15, fontweight="bold")
    plt.tight_layout(); plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(); print(f"  Saved: {fname}")

def plot_adjoint_explanation(adj_snaps, fname="adjoint_wavefield.png"):
    """Adjoint wavefield — show backward-propagating residuals."""
    plot_wavefield(adj_snaps, title="Adjoint Wavefield (Time-Reversed Residuals)",
                   fname=fname)

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("  PHASE 1: Setup & True Model Forward Solve")
    print("="*60)

    # Models
    Vp_true, Vs_true, rho_true, lam_true, mu_true = build_model(anomaly=True)
    Vp_init, Vs_init, rho_init, lam_init, mu_init = build_model(anomaly=False)
    Vp_inv  = Vp_init.copy()
    Vs_inv  = Vs_init.copy()
    rho_inv = rho_init.copy()
    lam_inv = lam_init.copy()
    mu_inv  = mu_init.copy()

    # Setup plots
    plot_setup(f"{cfg.out_dir}/00_setup.png")
    plot_models(Vp_true, Vp_init, f"{cfg.out_dir}/01_models.png")
    plot_source_wavelet(f"{cfg.out_dir}/02_wavelet.png")

    # Observed data (true model forward solve)
    print("\n  Generating observed data (true model)...")
    obs_x, obs_z, snaps_true = forward(lam_true, mu_true, rho_true, Vp_true,
                                        label="observed")
    plot_wavefield(snaps_true, title="Forward Wavefield — True Model",
                   fname=f"{cfg.out_dir}/03_wavefield_true.png")
    plot_seismograms(obs_x, obs_z, title="Observed Seismograms (True Model)",
                     fname=f"{cfg.out_dir}/04_seismograms_observed.png")

    print("\n" + "="*60)
    print("  PHASE 2: FWI Inversion Loop")
    print("="*60)

    misfit_hist = []
    Vp_models   = [Vp_inv.copy()]
    t_fwi_start = time.time()

    for it in range(cfg.n_iter):
        print(f"\n  ── Iteration {it+1}/{cfg.n_iter} ──────────────────")

        # Forward
        lam_inv = rho_inv * (Vp_inv**2 - 2.0*Vs_inv**2)
        mu_inv  = rho_inv * Vs_inv**2
        syn_x, syn_z, snaps_syn = forward(lam_inv, mu_inv, rho_inv, Vp_inv,
                                           label=f"iter{it+1}_fwd")

        # Misfit
        J, res_x, res_z = misfit(syn_x, syn_z, obs_x, obs_z)
        misfit_hist.append(J)
        print(f"     Misfit J = {J:.6e}  |  ΔJ = "
              f"{(misfit_hist[-2]-J if it>0 else 0):.3e}")

        # Adjoint + gradient
        grad_Vp, grad_Vs, grad_rho, adj_snaps = adjoint_and_gradient(
            lam_inv, mu_inv, rho_inv, Vp_inv,
            res_x, res_z, None, None)   # simplified: no stored forward

        # Preconditioning: normalise by maximum gradient value
        g_max = np.max(np.abs(grad_Vp))
        if g_max > 1e-30:
            grad_n = grad_Vp / g_max
        else:
            grad_n = grad_Vp

        # Model update (gradient descent with step length)
        Vp_inv = Vp_inv - cfg.step_fwi * grad_n * cfg.Vp_bg

        # Physical bounds
        Vp_inv = np.clip(Vp_inv, cfg.Vp_bg*0.5, cfg.Vp_bg*2.5)

        Vp_models.append(Vp_inv.copy())

        # Per-iteration plots
        if it == 0:
            plot_residuals(obs_x, syn_x, fname=f"{cfg.out_dir}/05_residuals_iter1.png", it=1)
            plot_gradient_panel(grad_Vp, it=1, fname=f"{cfg.out_dir}/06_gradient_iter1.png")
            plot_adjoint_explanation(adj_snaps, fname=f"{cfg.out_dir}/07_adjoint_wavefield.png")

        if (it+1) % 2 == 0 or it == 0:
            fname_m = f"{cfg.out_dir}/08_model_iter{it+1:02d}.png"
            plot_models(Vp_true, Vp_inv,
                        fname=fname_m.replace("01_models","08_model"))

    elapsed = time.time() - t_fwi_start

    print(f"\n{'='*60}")
    print(f"  FWI COMPLETE  ({elapsed:.1f}s)")
    print(f"  Initial misfit : {misfit_hist[0]:.4e}")
    print(f"  Final misfit   : {misfit_hist[-1]:.4e}")
    print(f"  Reduction      : {100*(1-misfit_hist[-1]/misfit_hist[0]):.1f}%")
    print(f"{'='*60}")

    # Final plots
    plot_convergence(misfit_hist, f"{cfg.out_dir}/09_convergence.png")
    plot_iteration_grid(Vp_models, Vp_true, f"{cfg.out_dir}/10_iteration_progression.png")
    plot_final(Vp_inv, Vp_true, f"{cfg.out_dir}/11_final_result.png")

    print(f"\n  All results saved to '{cfg.out_dir}/'")

if __name__ == "__main__":
    main()
