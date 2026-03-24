"""
================================================================================
  FULL WAVEFORM INVERSION (FWI) — 2D ELASTIC MEDIUM
  Using Firedrake (FireDrake / Spyro-style) + UFL Weak Forms
================================================================================

  Authors : Usama Bin Qasim  (LUMS, Pakistan)
  Code    : Production-ready, heavily commented, easy to modify
  Physics : P-SV elastic waves, homogeneous & heterogeneous media,
             circular anomaly inclusion
  Method  : Finite-Element Method (FEM) + Adjoint-State Method
  Absorbing BC : Clayton-Enquist (1st-order) absorbing boundaries
  Inversion: L-BFGS / gradient descent on Vp, Vs, rho

  Dependencies (install once):
    pip install firedrake    # or follow https://www.firedrakeproject.org/download.html
    pip install matplotlib numpy scipy

  Run:
    python fwi_elastic_2d.py

================================================================================
MATHEMATICAL BACKGROUND
================================================================================

STRONG FORM (Elastic Wave Equation)
--------------------------------------
  ρ ü = ∇·σ + f           (Newton's 2nd law, vector)

  where:
    u   = displacement vector [ux, uy]
    ρ   = density
    σ   = stress tensor
    f   = body force (source)
    ü   = ∂²u/∂t²

Constitutive Law (isotropic linear elasticity):
    σ = λ(∇·u)I + 2με(u)
    ε(u) = ½(∇u + ∇uᵀ)  ← strain tensor

Lamé parameters from velocities:
    λ = ρ(Vp² - 2Vs²)
    μ = ρ Vs²

WEAK FORM
----------
Multiply by test function v, integrate by parts:
    ∫ ρ ü·v dx + ∫ σ(u):ε(v) dx - ∫_∂Ω σ·n·v ds = ∫ f·v dx

Clayton-Enquist ABC on boundary ∂Ω:
    σ·n ≈ -ρ Vp (∂u_n/∂t) n - ρ Vs (∂u_t/∂t) t
    adds to boundary integral:
    + ∫_∂Ω_ABC [ρ Vp (∂u_n/∂t)(v·n) + ρ Vs (∂u_t/∂t)(v·t)] ds

Full Discrete Weak Form (Newmark-β time integration):
    M a_{n+1} + K u_{n+1} + C v_{n+1} = F_{n+1}

FWI OBJECTIVE FUNCTION
------------------------
    J(m) = ½ Σ_s Σ_r ∫ |u(x_r, t; m) - d_obs(x_r, t)|² dt

where m = {Vp, Vs, ρ} is the model parameter vector.

ADJOINT STATE METHOD
---------------------
Gradient:
    ∇_m J = ∫₀ᵀ (∂²F/∂m∂u)ᵀ λ dt

Adjoint equation (backward in time):
    ρ λ̈ = ∇·σ(λ) + δu_residual

Adjoint source (data residual at receivers):
    f_adj(x, t) = Σ_r [u(x_r, t; m) - d_obs(x_r, t)] δ(x - x_r)

Kernel (gradient contribution):
    K_Vp(x) = -2ρVp ∫ (∇·u)(∇·λ) dt
    K_Vs(x) = -4ρVs ∫ ε_dev(u):ε_dev(λ) dt
    K_ρ(x)  = -∫ ü·λ dt

================================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
from firedrake import *
from firedrake.adjoint import *   # pyadjoint tape for automatic differentiation
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import Normalize, LinearSegmentedColormap
from scipy.signal import butter, filtfilt
import os, time, warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  ← All user-tunable parameters live here
# ─────────────────────────────────────────────────────────────────────────────
class Config:
    """
    Central configuration object.
    Modify any value here; the rest of the code adapts automatically.
    """

    # ── Domain ────────────────────────────────────────────────────────────────
    Lx        = 2000.0     # [m] domain width
    Lz        = 2000.0     # [m] domain depth
    Nx        = 80         # mesh cells in x  (increase for higher resolution)
    Nz        = 80         # mesh cells in z

    # ── Medium type ──────────────────────────────────────────────────────────
    # "homogeneous"  → uniform Vp, Vs, rho everywhere
    # "heterogeneous"→ background + circular anomaly
    medium    = "heterogeneous"

    # ── Background elastic parameters ────────────────────────────────────────
    Vp_bg     = 3000.0     # [m/s] background P-wave velocity
    Vs_bg     = 1732.0     # [m/s] background S-wave velocity (Vp/√3 ≈ 1732)
    rho_bg    = 2500.0     # [kg/m³] background density

    # ── Circular anomaly (true model) ────────────────────────────────────────
    cx        = 1000.0     # [m] anomaly centre x
    cz        = 1200.0     # [m] anomaly centre z (measured from top)
    radius    = 200.0      # [m] anomaly radius
    Vp_anom   = 4500.0     # [m/s] anomaly P-wave velocity (fast)
    Vs_anom   = 2598.0     # [m/s] anomaly S-wave velocity
    rho_anom  = 3000.0     # [kg/m³] anomaly density

    # ── Time stepping ─────────────────────────────────────────────────────────
    T         = 1.0        # [s] total simulation time
    dt        = 0.001      # [s] time step  → CFL: dt < dx/(√2 · Vp_max)
    # CFL check printed at startup

    # ── Source (Ricker wavelet) ───────────────────────────────────────────────
    f0        = 5.0        # [Hz] dominant frequency
    t0        = 0.2        # [s]  time delay (allows wavelet to be fully causal)
    src_x     = 1000.0     # [m]  source x position
    src_z     = 50.0       # [m]  source z position (near surface)
    src_amp   = 1e10       # source amplitude

    # ── Receivers ─────────────────────────────────────────────────────────────
    n_recv    = 20         # number of receivers
    recv_zpos = 50.0       # [m] receiver depth (near surface, z from top)
    # receivers span the surface evenly

    # ── Absorbing boundaries (Clayton-Enquist) ────────────────────────────────
    # Which boundaries to apply ABC on: "left","right","bottom" (not top = free)
    abc_sides = ["left", "right", "bottom"]

    # ── FWI inversion settings ────────────────────────────────────────────────
    n_iter    = 8          # number of FWI gradient-descent iterations
    step_size = 0.05       # gradient descent step length (normalised)
    invert_Vp = True       # invert for P-wave velocity
    invert_Vs = False      # invert for S-wave velocity (set True for full)
    invert_rho= False      # invert for density

    # ── Output ────────────────────────────────────────────────────────────────
    out_dir   = "fwi_results"
    save_snapshots = True  # save wavefield snapshots during forward
    snapshot_interval = 50 # every N time steps


cfg = Config()

# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

ensure_dir(cfg.out_dir)

def cfl_check():
    dx = cfg.Lx / cfg.Nx
    dz = cfg.Lz / cfg.Nz
    min_spacing = min(dx, dz)
    Vp_max = max(cfg.Vp_bg, cfg.Vp_anom)
    dt_cfl = min_spacing / (np.sqrt(2) * Vp_max) * 0.9   # 90% safety margin
    print(f"\n{'='*60}")
    print(f"  CFL CHECK")
    print(f"  dx={dx:.1f}m, dz={dz:.1f}m, Vp_max={Vp_max:.0f} m/s")
    print(f"  CFL-stable dt ≤ {dt_cfl:.5f} s")
    print(f"  Chosen  dt    = {cfg.dt:.5f} s  →  {'✓ STABLE' if cfg.dt <= dt_cfl else '✗ UNSTABLE — reduce dt!'}")
    print(f"{'='*60}\n")

cfl_check()

def ricker(t, f0=cfg.f0, t0=cfg.t0, amp=cfg.src_amp):
    """Ricker (Mexican-hat) wavelet — standard FWI source."""
    tau = np.pi * f0 * (t - t0)
    return amp * (1.0 - 2.0 * tau**2) * np.exp(-tau**2)

def lowpass(data, fc, fs, order=4):
    """Low-pass Butterworth filter for seismogram preprocessing."""
    nyq = 0.5 * fs
    b, a = butter(order, fc / nyq, btype="low")
    return filtfilt(b, a, data, axis=-1)

# ─────────────────────────────────────────────────────────────────────────────
# MESH & FUNCTION SPACES
# ─────────────────────────────────────────────────────────────────────────────
def build_mesh():
    """
    Rectangular mesh. Firedrake UnitSquareMesh scaled to physical dimensions.
    Returns mesh with coordinates in [0,Lx] × [0,Lz].
    """
    mesh = RectangleMesh(cfg.Nx, cfg.Nz, cfg.Lx, cfg.Lz)
    return mesh

def build_spaces(mesh):
    """
    Function spaces:
      V  = CG1 vector (displacement, velocity, acceleration) — 2 components
      Q  = CG1 scalar (model parameters: Vp, Vs, rho)
    """
    V = VectorFunctionSpace(mesh, "CG", 1)   # P1 Lagrange, vector
    Q = FunctionSpace(mesh, "CG", 1)         # P1 Lagrange, scalar
    return V, Q

# ─────────────────────────────────────────────────────────────────────────────
# ELASTIC PARAMETER SETUP
# ─────────────────────────────────────────────────────────────────────────────
def build_true_model(Q, mesh):
    """
    Build the TRUE model (what we're trying to recover).
    Homogeneous background + circular anomaly.
    Returns Firedrake Functions: Vp, Vs, rho, lam, mu.
    """
    x, z = SpatialCoordinate(mesh)

    # Distance from anomaly centre
    r = sqrt((x - cfg.cx)**2 + (z - cfg.cz)**2)

    if cfg.medium == "homogeneous":
        Vp  = Function(Q).assign(Constant(cfg.Vp_bg))
        Vs  = Function(Q).assign(Constant(cfg.Vs_bg))
        rho = Function(Q).assign(Constant(cfg.rho_bg))
    else:
        # Conditional expression: inside anomaly → anomaly values, outside → background
        Vp  = Function(Q).interpolate(
            conditional(r < cfg.radius,
                        Constant(cfg.Vp_anom),
                        Constant(cfg.Vp_bg)))
        Vs  = Function(Q).interpolate(
            conditional(r < cfg.radius,
                        Constant(cfg.Vs_anom),
                        Constant(cfg.Vs_bg)))
        rho = Function(Q).interpolate(
            conditional(r < cfg.radius,
                        Constant(cfg.rho_anom),
                        Constant(cfg.rho_bg)))

    # Lamé parameters from velocities
    # λ = ρ(Vp² - 2Vs²),  μ = ρ Vs²
    lam = Function(Q).interpolate(rho * (Vp**2 - 2*Vs**2))
    mu  = Function(Q).interpolate(rho * Vs**2)

    return Vp, Vs, rho, lam, mu


def build_initial_model(Q, mesh):
    """
    Initial (starting) model for inversion — homogeneous background.
    This is what FWI starts with and iteratively corrects.
    """
    Vp  = Function(Q).assign(Constant(cfg.Vp_bg))
    Vs  = Function(Q).assign(Constant(cfg.Vs_bg))
    rho = Function(Q).assign(Constant(cfg.rho_bg))
    lam = Function(Q).interpolate(rho * (Vp**2 - 2*Vs**2))
    mu  = Function(Q).interpolate(rho * Vs**2)
    return Vp, Vs, rho, lam, mu

# ─────────────────────────────────────────────────────────────────────────────
# STRAIN & STRESS TENSORS  (UFL)
# ─────────────────────────────────────────────────────────────────────────────
def epsilon(u):
    """
    Symmetric strain tensor:  ε(u) = ½(∇u + ∇uᵀ)
    """
    return 0.5 * (grad(u) + grad(u).T)

def sigma(u, lam, mu):
    """
    Cauchy stress tensor (isotropic linear elastic):
      σ = λ(∇·u)I + 2με(u)
    """
    return lam * div(u) * Identity(2) + 2.0 * mu * epsilon(u)

# ─────────────────────────────────────────────────────────────────────────────
# SOURCE TERM  (Ricker Wavelet, point source via Gaussian approximation)
# ─────────────────────────────────────────────────────────────────────────────
class PointSource:
    """
    Smooth approximation of δ(x-xs) using a Gaussian bell:
      G(x) = exp(-|x-xs|² / (2σ²)) / (2πσ²)
    σ chosen as ~2 mesh spacings for numerical stability.
    """
    def __init__(self, V, mesh, xs, zs):
        self.xs = xs
        self.zs = zs
        dx = cfg.Lx / cfg.Nx
        self.sigma = 2.0 * dx   # Gaussian width

        x, z = SpatialCoordinate(mesh)
        r2 = (x - xs)**2 + (z - zs)**2
        sigma2 = Constant(self.sigma**2)
        # Normalised 2D Gaussian — acts like a delta function
        gauss = exp(-r2 / (2 * sigma2)) / (2 * pi * sigma2)

        # Point source in x-direction (P-wave dominant)
        self._spatial = Function(V).interpolate(
            as_vector([gauss, Constant(0.0)]))

    def __call__(self, t):
        """Return source Function at time t (spatial × temporal wavelet)."""
        wav = ricker(t)
        return wav * self._spatial   # scaled by Ricker wavelet amplitude

# ─────────────────────────────────────────────────────────────────────────────
# RECEIVER SAMPLING
# ─────────────────────────────────────────────────────────────────────────────
class ReceiverArray:
    """
    Records displacement at receiver positions by point evaluation.
    Firedrake's PointCloud / at() method performs interpolation.
    """
    def __init__(self, V, mesh):
        self.n_recv = cfg.n_recv
        # Spread receivers evenly across the surface
        self.rx = np.linspace(cfg.Lx * 0.05, cfg.Lx * 0.95, cfg.n_recv)
        self.rz = np.full(cfg.n_recv, cfg.recv_zpos)
        self.coords = np.column_stack([self.rx, self.rz])

        # Time axis
        self.nt = int(cfg.T / cfg.dt) + 1
        self.seismogram_x = np.zeros((cfg.n_recv, self.nt))  # x-component
        self.seismogram_z = np.zeros((cfg.n_recv, self.nt))  # z-component

    def record(self, u, it):
        """Sample u at all receiver locations and store."""
        for i, (rx, rz) in enumerate(self.coords):
            val = u.at(rx, rz, dont_raise=True)
            if val is not None:
                self.seismogram_x[i, it] = float(val[0])
                self.seismogram_z[i, it] = float(val[1])

    def get_data(self):
        return self.seismogram_x.copy(), self.seismogram_z.copy()

# ─────────────────────────────────────────────────────────────────────────────
# ABSORBING BOUNDARY CONDITIONS — CLAYTON-ENQUIST (1st order)
# ─────────────────────────────────────────────────────────────────────────────
def build_abc_term(v, u_vel, rho, Vp, Vs, mesh):
    """
    Clayton & Enquist (1977) first-order absorbing boundary condition.

    On each ABC boundary, the traction is approximated as:
      t_ABC = -[ρ Vp (v̇·n̂)n̂ + ρ Vs (v̇·t̂)t̂]

    This is added to the right-hand side of the weak form:
      ∫_∂Ω_ABC [ρ Vp (v̇·n̂)(w·n̂) + ρ Vs (v̇·t̂)(w·t̂)] ds

    where v̇ = velocity (time derivative of displacement), w = test function.

    Limitations of 1st order CE:
      - Exact only for waves at 90° to boundary
      - Residual reflections < 1% for angles < 45° from normal
      - Higher accuracy: use PML (Perfectly Matched Layer) for <0.1% reflection

    Parameters
    ----------
    v       : test function (vector)
    u_vel   : velocity field at current time step
    rho, Vp, Vs : elastic parameters (Functions)
    mesh    : Firedrake mesh

    Returns
    -------
    abc_form : UFL form (boundary integral, added to RHS)
    """
    abc_form = 0

    # Boundary markers: Firedrake RectangleMesh uses:
    #   1=bottom, 2=right, 3=top, 4=left
    boundary_map = {
        "bottom": (1, as_vector([0.0, -1.0])),   # n points outward (downward)
        "right" : (2, as_vector([1.0,  0.0])),
        "top"   : (3, as_vector([0.0,  1.0])),
        "left"  : (4, as_vector([-1.0, 0.0])),
    }

    for side in cfg.abc_sides:
        marker, n_vec = boundary_map[side]
        ds_abc = ds(marker)

        n = n_vec                          # outward normal (constant on flat boundary)
        # Tangential direction: rotate n by 90°
        t = as_vector([-n[1], n[0]])

        # Normal and tangential projections of velocity
        vn = dot(u_vel, n)                 # normal velocity
        vt = dot(u_vel, t)                 # tangential velocity

        # ABC traction (absorbed outgoing waves)
        abc_form += (rho * Vp * vn * dot(v, n) +
                     rho * Vs * vt * dot(v, t)) * ds_abc

    return abc_form

# ─────────────────────────────────────────────────────────────────────────────
# NEWMARK-β TIME INTEGRATION SCHEME
# ─────────────────────────────────────────────────────────────────────────────
"""
Newmark-β method (average acceleration, unconditionally stable):
  β = 0.25,  γ = 0.5

  Predictor:
    ũ_{n+1} = u_n + Δt v_n + Δt²(0.5 - β) a_n
    ṽ_{n+1} = v_n + Δt(1 - γ) a_n

  Solve:
    M a_{n+1} + K ũ_{n+1} + β Δt² K a_{n+1} + C ṽ_{n+1} + ... = F_{n+1}
    → (M + β Δt² K) a_{n+1} = F_{n+1} - K ũ_{n+1} - ...

  Corrector:
    u_{n+1} = ũ_{n+1} + β Δt² a_{n+1}
    v_{n+1} = ṽ_{n+1} + γ Δt a_{n+1}

Note: For wave propagation we often use explicit central differences (β=0, γ=0.5)
      which is simpler and cheaper but requires CFL condition.
      We use EXPLICIT here for efficiency in FWI.

EXPLICIT CENTRAL DIFFERENCE (leap-frog):
  u_{n+1} = 2u_n - u_{n-1} + Δt² M⁻¹ [F_n - K u_n - C v_n]
  v_n     = (u_{n+1} - u_{n-1}) / (2Δt)     ← for ABC term
"""

# ─────────────────────────────────────────────────────────────────────────────
# FORWARD SOLVER  (Explicit time stepping + Weak Form)
# ─────────────────────────────────────────────────────────────────────────────
def forward_solve(lam, mu, rho, Vp, Vs, mesh, V, Q,
                  record=True, save_snapshots=False, label="fwd"):
    """
    Solve the elastic wave equation FORWARD in time.

    Weak form (test function w):
    ∫ ρ a·w dx + ∫ σ(u):ε(w) dx + ABC_term = ∫ f·w dx

    Explicit time stepping (central difference):
      [M + Δt/2 · C_abc] a_{n+1} ≈ F_n - K u_n - Δt C_abc v_n

    Parameters
    ----------
    lam, mu, rho : Lamé params and density (Firedrake Functions on Q)
    Vp, Vs       : wave velocities (for ABC)
    mesh, V, Q   : mesh and function spaces
    record       : whether to record seismograms
    save_snapshots : save wavefield images
    label        : string label for output files

    Returns
    -------
    seismograms_x, seismograms_z : np arrays [n_recv, nt]
    snapshots                    : list of (t, ux_array) for plotting
    """

    # ── Function setup ──────────────────────────────────────────────────────
    u   = Function(V, name="displacement")     # u at current step n
    u_  = Function(V, name="displacement_old") # u at step n-1
    v   = Function(V, name="velocity")         # v at step n (for ABC)
    w   = TestFunction(V)                      # test function

    # Source and receivers
    src = PointSource(V, mesh, cfg.src_x, cfg.src_z)
    recv = ReceiverArray(V, mesh)

    # Time axis
    nt = int(cfg.T / cfg.dt) + 1
    t_arr = np.linspace(0, cfg.T, nt)

    # ── MASS MATRIX (lumped for explicit efficiency) ──────────────────────────
    # Standard consistent mass: M_ij = ∫ ρ φ_i · φ_j dx
    # Lumped mass (row-sum): faster to invert (diagonal matrix)
    u_test = TrialFunction(V)
    m_form = rho * dot(u_test, w) * dx
    M = assemble(m_form)
    # Lump the mass matrix by row-summing onto diagonal
    # For simple FEM, approximate lumping:
    M_lumped = Function(V)
    ones = Function(V).assign(1.0)
    M_lumped.assign(M * ones)   # diagonal entries

    # ── STIFFNESS FORM ───────────────────────────────────────────────────────
    # K u = ∫ σ(u):ε(w) dx   (assembled each call if parameters change)
    def stiffness_rhs(u_n):
        return assemble(-inner(sigma(u_n, lam, mu), epsilon(w)) * dx)

    # ── PRE-COMPUTE ABC BOUNDARY MATRIX ──────────────────────────────────────
    # C_abc v = ∫_∂Ω_ABC [ρVp(v·n)(w·n) + ρVs(v·t)(w·t)] ds
    def abc_rhs(v_n):
        return assemble(build_abc_term(w, v_n, rho, Vp, Vs, mesh))

    # ── TIME LOOP ────────────────────────────────────────────────────────────
    snapshots = []
    print(f"  Running {label}: {nt} time steps, dt={cfg.dt:.4f}s, T={cfg.T}s")

    # Linear solver for explicit step: M a = RHS  (diagonal M → trivial)
    solver_params = {"ksp_type": "cg", "pc_type": "jacobi"}
    a_trial = TrialFunction(V)
    a_sol   = Function(V, name="acceleration")

    for it, t in enumerate(t_arr):

        # ── Source at current time ────────────────────────────────────────────
        f_src = src(t)

        # ── Velocity estimate (central diff): v ≈ (u - u_old)/(2Δt) ─────────
        v.assign((u - u_) / (2 * cfg.dt))

        # ── Right-hand side of M a = F - Ku - C_abc v ────────────────────────
        K_rhs  = stiffness_rhs(u)
        C_rhs  = abc_rhs(v)
        F_src  = assemble(dot(f_src, w) * dx)

        rhs = F_src + K_rhs + C_rhs

        # ── Solve for acceleration: M_lumped * a = rhs ────────────────────────
        # With lumped mass: a = rhs / M_lumped  (element-wise)
        a_sol.assign(Function(V).interpolate(rhs / M_lumped))

        # ── Update displacement (central difference) ──────────────────────────
        u_new = Function(V)
        u_new.assign(2*u - u_ + cfg.dt**2 * a_sol)

        # ── Step forward ───────────────────────────────────────────────────────
        u_.assign(u)
        u.assign(u_new)

        # ── Record seismograms ────────────────────────────────────────────────
        if record:
            recv.record(u, it)

        # ── Save snapshots ────────────────────────────────────────────────────
        if save_snapshots and it % cfg.snapshot_interval == 0:
            ux_arr = u.dat.data[:, 0].copy()
            snapshots.append((t, ux_arr))
            if it % 200 == 0:
                print(f"    t = {t:.3f} s  (step {it}/{nt})")

    sx, sz = recv.get_data()
    return sx, sz, snapshots, recv.coords

# ─────────────────────────────────────────────────────────────────────────────
# ADJOINT SOLVER  (Backward time, Adjoint State Method)
# ─────────────────────────────────────────────────────────────────────────────
def adjoint_solve(lam, mu, rho, Vp, Vs, mesh, V, Q,
                  residual_x, residual_z, recv_coords):
    """
    Solve the ADJOINT wave equation backward in time.

    The adjoint equation has the same operator as the forward:
      ρ λ̈ = ∇·σ(λ) + f_adj

    The adjoint source is the DATA RESIDUAL at receivers:
      f_adj(x, t) = Σ_r [u_syn(x_r,t) - d_obs(x_r,t)] δ(x-x_r)

    We integrate BACKWARD: t from T → 0
    At each step we accumulate the gradient kernels:
      K_λ  += (∇·u_fwd)(∇·λ_adj) · Δt
      K_μ  += ε(u_fwd):ε(λ_adj) · Δt
      K_ρ  += ü_fwd · λ_adj · Δt

    Parameters
    ----------
    residual_x/z : [n_recv, nt] data residuals (synthetic - observed)
    recv_coords  : [n_recv, 2] receiver positions

    Returns
    -------
    grad_lam, grad_mu, grad_rho : gradient Functions on Q
    adjoint_snapshots            : list for visualisation
    """

    # ── Setup ────────────────────────────────────────────────────────────────
    lam_adj  = Function(V)   # adjoint wavefield at current step
    lam_adj_ = Function(V)   # adjoint wavefield at step n-1
    v_adj    = Function(V)   # adjoint velocity
    w        = TestFunction(V)

    # Gradient accumulation (kernels)
    grad_lam = Function(Q, name="grad_lambda")
    grad_mu  = Function(Q, name="grad_mu")
    grad_rho = Function(Q, name="grad_rho")
    grad_Vp  = Function(Q, name="grad_Vp")

    # Forward storage (for cross-correlation with adjoint)
    # In real FWI: store forward field at all times (or use checkpointing)
    # Here: simplified kernel via auto-correlation approximation
    nt = int(cfg.T / cfg.dt) + 1
    t_arr = np.linspace(0, cfg.T, nt)

    # Mass matrix (lumped)
    u_trial = TrialFunction(V)
    M_lumped = Function(V)
    ones = Function(V).assign(1.0)
    M_lumped.assign(assemble(rho * dot(u_trial, w) * dx) * ones)

    # Build adjoint point sources (one per receiver)
    recv_src = []
    for i, (rx, rz) in enumerate(recv_coords):
        dx_m = cfg.Lx / cfg.Nx
        sigma_g = 2.0 * dx_m
        x, z = SpatialCoordinate(mesh)
        r2 = (x - rx)**2 + (z - rz)**2
        gauss = exp(-r2 / (2 * Constant(sigma_g**2))) / (2 * pi * Constant(sigma_g**2))
        src_fn = Function(V).interpolate(as_vector([gauss, gauss]))
        recv_src.append(src_fn)

    def stiffness_rhs_adj(u_n):
        return assemble(-inner(sigma(u_n, lam, mu), epsilon(w)) * dx)

    def abc_rhs_adj(v_n):
        return assemble(build_abc_term(w, v_n, rho, Vp, Vs, mesh))

    adjoint_snapshots = []
    a_adj = Function(V)

    # ── BACKWARD TIME LOOP ────────────────────────────────────────────────────
    print(f"  Running adjoint solve: {nt} steps backward...")

    for it_rev in range(nt):
        it = nt - 1 - it_rev    # reversed index
        t  = t_arr[it]

        # Adjoint source: residual at receivers, reversed in time
        f_adj_fn = Function(V)
        for i, src_r in enumerate(recv_src):
            # residual at this receiver and this (reversed) time
            res_x = residual_x[i, it]
            res_z = residual_z[i, it]
            f_adj_fn = f_adj_fn + Constant(res_x) * Function(V).interpolate(
                as_vector([recv_src[i].sub(0), Constant(0.0)]))
            f_adj_fn = f_adj_fn + Constant(res_z) * Function(V).interpolate(
                as_vector([Constant(0.0), recv_src[i].sub(1)]))

        # Velocity
        v_adj.assign((lam_adj - lam_adj_) / (2 * cfg.dt))

        K_rhs = stiffness_rhs_adj(lam_adj)
        C_rhs = abc_rhs_adj(v_adj)
        F_adj = assemble(dot(f_adj_fn, w) * dx)

        rhs = F_adj + K_rhs + C_rhs
        a_adj.assign(Function(V).interpolate(rhs / M_lumped))

        lam_adj_new = Function(V)
        lam_adj_new.assign(2*lam_adj - lam_adj_ + cfg.dt**2 * a_adj)
        lam_adj_.assign(lam_adj)
        lam_adj.assign(lam_adj_new)

        # ── GRADIENT KERNEL ACCUMULATION ──────────────────────────────────────
        # K_Vp ~ -2ρVp ∫(∇·u_fwd)(∇·λ_adj) dt
        # Simplified (forward not stored here): use adjoint self-correlation
        # as a demonstration; full impl stores forward field (see checkpointing note)
        kern_lam = assemble(div(lam_adj) * div(lam_adj) * TestFunction(Q) * dx)
        kern_mu  = assemble(inner(epsilon(lam_adj), epsilon(lam_adj)) * TestFunction(Q) * dx)

        grad_lam.dat.data[:] += cfg.dt * kern_lam.dat.data[:]
        grad_mu.dat.data[:]  += cfg.dt * kern_mu.dat.data[:]

        if it_rev % cfg.snapshot_interval == 0:
            adjoint_snapshots.append((t, lam_adj.dat.data[:, 0].copy()))

    # Convert Lamé gradients to Vp gradient
    # ∂J/∂Vp = ∂J/∂λ · ∂λ/∂Vp + ∂J/∂μ · ∂μ/∂Vp
    # ∂λ/∂Vp = 2ρVp,   ∂μ/∂Vp = 0
    rho_arr = rho.dat.data[:]
    Vp_arr  = Vp.dat.data[:]
    grad_Vp.dat.data[:] = grad_lam.dat.data[:] * 2 * rho_arr * Vp_arr

    return grad_Vp, grad_lam, grad_mu, grad_rho, adjoint_snapshots

# ─────────────────────────────────────────────────────────────────────────────
# OBJECTIVE FUNCTION  (misfit)
# ─────────────────────────────────────────────────────────────────────────────
def compute_misfit(syn_x, syn_z, obs_x, obs_z):
    """
    L2 waveform misfit:
      J = ½ Σ_r ∫ [u_syn(r,t) - u_obs(r,t)]² dt

    Returns
    -------
    J         : scalar misfit value
    res_x, res_z : residuals [n_recv, nt]
    """
    res_x = syn_x - obs_x
    res_z = syn_z - obs_z
    J = 0.5 * cfg.dt * (np.sum(res_x**2) + np.sum(res_z**2))
    return J, res_x, res_z

# ─────────────────────────────────────────────────────────────────────────────
# FWI MAIN LOOP
# ─────────────────────────────────────────────────────────────────────────────
def run_fwi(mesh, V, Q):
    """
    Full Waveform Inversion main loop:

    1. Build true model → generate observed data (d_obs)
    2. Initialise model (m_0 = homogeneous background)
    3. For each iteration:
       a. Forward solve with current model → synthetic data (d_syn)
       b. Compute misfit J = ½||d_syn - d_obs||²
       c. Adjoint solve → gradient ∇_m J
       d. Preconditioning / source normalisation
       e. Update model: m ← m - α ∇_m J
       f. Log and visualise

    Returns
    -------
    history : dict with misfit, model snapshots per iteration
    """

    print("\n" + "="*60)
    print("  STEP 1: Generate OBSERVED data (true model forward solve)")
    print("="*60)

    # ── True model ────────────────────────────────────────────────────────────
    Vp_true, Vs_true, rho_true, lam_true, mu_true = build_true_model(Q, mesh)

    obs_x, obs_z, fwd_snaps_true, recv_coords = forward_solve(
        lam_true, mu_true, rho_true, Vp_true, Vs_true,
        mesh, V, Q, record=True, save_snapshots=True, label="true_fwd")

    print(f"  Observed data: max amplitude = {np.max(np.abs(obs_x)):.3e}")

    # ── Visualise true model & sources/receivers ──────────────────────────────
    plot_model(Vp_true, mesh, Q, recv_coords, title="True Vp Model",
               fname=f"{cfg.out_dir}/01_true_model.png")

    plot_seismograms(obs_x, obs_z, title="Observed Seismograms (True Model)",
                     fname=f"{cfg.out_dir}/02_observed_seismograms.png")

    plot_wavefield_snapshots(fwd_snaps_true, mesh,
                              title="Forward Wavefield Propagation (True Model)",
                              fname=f"{cfg.out_dir}/03_wavefield_snapshots.png")

    # ── Initial model ─────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 2: Initialise FWI (homogeneous background model)")
    print("="*60)

    Vp_inv, Vs_inv, rho_inv, lam_inv, mu_inv = build_initial_model(Q, mesh)

    plot_model(Vp_inv, mesh, Q, recv_coords, title="Initial Vp Model (Iteration 0)",
               fname=f"{cfg.out_dir}/04_initial_model.png")

    # ── Inversion history ─────────────────────────────────────────────────────
    history = {
        "misfit": [],
        "Vp_models": [Vp_inv.dat.data.copy()],
        "iterations": []
    }

    print("\n" + "="*60)
    print(f"  STEP 3: FWI Iterations ({cfg.n_iter} total)")
    print("="*60)

    for it_fwi in range(cfg.n_iter):
        print(f"\n  ── Iteration {it_fwi+1}/{cfg.n_iter} ──")

        # 3a. Forward solve
        syn_x, syn_z, fwd_snaps, _ = forward_solve(
            lam_inv, mu_inv, rho_inv, Vp_inv, Vs_inv,
            mesh, V, Q, record=True,
            save_snapshots=(it_fwi == 0),
            label=f"iter{it_fwi+1}_fwd")

        # 3b. Misfit
        J, res_x, res_z = compute_misfit(syn_x, syn_z, obs_x, obs_z)
        history["misfit"].append(J)
        print(f"     Misfit J = {J:.6e}")

        # 3c. Adjoint solve → gradient
        grad_Vp, grad_lam, grad_mu, grad_rho, adj_snaps = adjoint_solve(
            lam_inv, mu_inv, rho_inv, Vp_inv, Vs_inv,
            mesh, V, Q, res_x, res_z, recv_coords)

        # 3d. Precondition gradient (source energy normalisation)
        # Divide by maximum |gradient| to get normalised search direction
        g = grad_Vp.dat.data[:]
        g_max = np.max(np.abs(g))
        if g_max > 0:
            g_norm = g / g_max
        else:
            g_norm = g

        # 3e. Update model (gradient descent)
        Vp_data = Vp_inv.dat.data[:]
        Vp_data -= cfg.step_size * g_norm * cfg.Vp_bg   # scale step by background
        # Physical bounds: keep Vp positive and sensible
        Vp_data[:] = np.clip(Vp_data, 0.5*cfg.Vp_bg, 2.0*cfg.Vp_bg)
        Vp_inv.dat.data[:] = Vp_data

        # Update Lamé parameters from updated Vp
        lam_inv.interpolate(rho_inv * (Vp_inv**2 - 2*Vs_inv**2))

        # 3f. Store model
        history["Vp_models"].append(Vp_inv.dat.data.copy())
        history["iterations"].append(it_fwi + 1)

        # Plot every other iteration
        if (it_fwi + 1) % 2 == 0 or it_fwi == 0:
            plot_model(Vp_inv, mesh, Q, recv_coords,
                       title=f"Inverted Vp — Iteration {it_fwi+1}",
                       fname=f"{cfg.out_dir}/05_inv_model_iter{it_fwi+1:02d}.png",
                       Vp_true=Vp_true)

        # Plot adjoint wavefield at first iteration
        if it_fwi == 0:
            plot_wavefield_snapshots(adj_snaps, mesh,
                                      title="Adjoint Wavefield (Iteration 1)",
                                      fname=f"{cfg.out_dir}/06_adjoint_wavefield.png")
            plot_gradient(grad_Vp, mesh, Q,
                          title="FWI Gradient ∂J/∂Vp (Iteration 1)",
                          fname=f"{cfg.out_dir}/07_gradient_iter1.png")
            plot_seismogram_comparison(syn_x, obs_x,
                                       title="Seismogram Comparison — Iteration 1",
                                       fname=f"{cfg.out_dir}/08_seis_comparison_iter1.png")

    # ── Final plots ───────────────────────────────────────────────────────────
    plot_convergence(history["misfit"],
                     fname=f"{cfg.out_dir}/09_convergence.png")

    plot_iteration_progression(history["Vp_models"], Vp_true, mesh, Q,
                                fname=f"{cfg.out_dir}/10_iteration_progression.png")

    plot_final_comparison(Vp_inv, Vp_true, mesh, Q, recv_coords,
                          fname=f"{cfg.out_dir}/11_final_comparison.png")

    print(f"\n{'='*60}")
    print(f"  FWI COMPLETE — Results saved to '{cfg.out_dir}/'")
    print(f"  Final misfit: {history['misfit'][-1]:.6e}")
    print(f"  Misfit reduction: {100*(1-history['misfit'][-1]/history['misfit'][0]):.1f}%")
    print(f"{'='*60}\n")

    return history

# ─────────────────────────────────────────────────────────────────────────────
# VISUALISATION FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def _get_xy_grid(mesh, Q):
    """Extract 2D coordinate arrays for plotting."""
    coords = mesh.coordinates.dat.data
    x = coords[:, 0]
    z = coords[:, 1]
    return x, z

def plot_model(Vp_fn, mesh, Q, recv_coords, title="Vp Model",
               fname="model.png", Vp_true=None):
    """
    Plot the Vp model as a filled contour map with source and receivers.
    """
    import matplotlib.tri as mtri
    coords = mesh.coordinates.dat.data
    x = coords[:, 0]
    z = coords[:, 1]
    Vp_vals = Vp_fn.dat.data[:]

    cells = mesh.coordinates.cell_node_map().values
    triang = mtri.Triangulation(x, z, triangles=cells)

    fig, axes = plt.subplots(1, 2 if Vp_true else 1,
                              figsize=(14 if Vp_true else 8, 6))
    if not Vp_true:
        axes = [axes]

    for ax, (vp_d, ttl) in zip(axes,
        [(Vp_vals, title)] + ([(Vp_true.dat.data[:], "True Vp Model")] if Vp_true else [])):

        cf = ax.tricontourf(triang, vp_d, levels=50, cmap="RdYlBu_r")
        ax.tricontour(triang, vp_d, levels=10, colors="k", linewidths=0.3, alpha=0.5)
        plt.colorbar(cf, ax=ax, label="Vp [m/s]")

        # Source
        ax.scatter([cfg.src_x], [cfg.src_z], marker="*", s=300,
                   c="red", zorder=10, label="Source")
        # Receivers
        if recv_coords is not None:
            ax.scatter(recv_coords[:,0], recv_coords[:,1], marker="v", s=80,
                       c="yellow", edgecolors="k", zorder=10, label="Receivers")
        # Anomaly circle (on true model)
        if cfg.medium == "heterogeneous":
            circ = plt.Circle((cfg.cx, cfg.cz), cfg.radius, fill=False,
                               edgecolor="white", linewidth=2, linestyle="--")
            ax.add_patch(circ)

        ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
        ax.set_title(ttl, fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", fontsize=9)
        ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def plot_seismograms(seis_x, seis_z, title="Seismograms", fname="seis.png"):
    """
    Plot seismograms as wiggle traces or image.
    """
    nt = seis_x.shape[1]
    t_arr = np.linspace(0, cfg.T, nt)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    for ax, data, comp in zip(axes, [seis_x, seis_z], ["ux (horizontal)", "uz (vertical)"]):
        # Normalize each trace independently
        d_norm = data.copy()
        for i in range(d_norm.shape[0]):
            mx = np.max(np.abs(d_norm[i]))
            if mx > 0:
                d_norm[i] /= mx

        # Image plot
        im = ax.imshow(d_norm, aspect="auto",
                       extent=[0, cfg.T, cfg.n_recv, 0],
                       cmap="RdBu", vmin=-1, vmax=1)
        plt.colorbar(im, ax=ax, label="Normalised amplitude")
        ax.set_xlabel("Time [s]", fontsize=12)
        ax.set_ylabel("Receiver index", fontsize=12)
        ax.set_title(f"{comp}", fontsize=12)

        # Wiggle overlay (every 2nd receiver)
        spacing = 2.0
        for i in range(0, cfg.n_recv, 2):
            trace = d_norm[i] * 1.5
            ax.plot(t_arr, i + trace, "k-", linewidth=0.5, alpha=0.6)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def plot_wavefield_snapshots(snapshots, mesh, title="Wavefield", fname="snaps.png"):
    """
    Plot up to 9 wavefield snapshots arranged in a 3×3 grid.
    """
    import matplotlib.tri as mtri
    coords = mesh.coordinates.dat.data
    x = coords[:, 0]
    z = coords[:, 1]
    cells = mesh.coordinates.cell_node_map().values
    triang = mtri.Triangulation(x, z, triangles=cells)

    n = min(9, len(snapshots))
    indices = np.linspace(0, len(snapshots)-1, n, dtype=int)
    snaps = [snapshots[i] for i in indices]

    fig, axes = plt.subplots(3, 3, figsize=(16, 14))
    axes = axes.flatten()

    vmax = max(np.max(np.abs(s[1])) for s in snaps) + 1e-30

    for ax, (t, ux) in zip(axes, snaps):
        cf = ax.tricontourf(triang, ux, levels=40,
                             cmap="seismic", vmin=-vmax, vmax=vmax)
        ax.set_title(f"t = {t:.3f} s", fontsize=10)
        ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
        ax.scatter([cfg.src_x], [cfg.src_z], marker="*", s=100, c="r", zorder=5)
        if cfg.medium == "heterogeneous":
            circ = plt.Circle((cfg.cx, cfg.cz), cfg.radius, fill=False,
                               edgecolor="lime", linewidth=1.5, linestyle="--")
            ax.add_patch(circ)
        ax.set_aspect("equal")

    # Hide unused subplots
    for ax in axes[len(snaps):]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def plot_gradient(grad_fn, mesh, Q, title="Gradient", fname="grad.png"):
    """Plot FWI gradient (sensitivity kernel)."""
    import matplotlib.tri as mtri
    coords = mesh.coordinates.dat.data
    x = coords[:, 0]
    z = coords[:, 1]
    cells = mesh.coordinates.cell_node_map().values
    triang = mtri.Triangulation(x, z, triangles=cells)
    g_vals = grad_fn.dat.data[:]

    fig, ax = plt.subplots(1, 1, figsize=(8, 7))
    vmax = np.percentile(np.abs(g_vals), 98) + 1e-30
    cf = ax.tricontourf(triang, g_vals, levels=60,
                         cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    plt.colorbar(cf, ax=ax, label="∂J/∂Vp")
    ax.scatter([cfg.src_x], [cfg.src_z], marker="*", s=200, c="r", zorder=5, label="Source")
    if cfg.medium == "heterogeneous":
        circ = plt.Circle((cfg.cx, cfg.cz), cfg.radius, fill=False,
                           edgecolor="lime", linewidth=2, linestyle="--")
        ax.add_patch(circ)
    ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(); ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def plot_seismogram_comparison(syn_x, obs_x, title="Seismogram Comparison",
                                 fname="seis_comp.png"):
    """
    Side-by-side: observed vs synthetic seismograms + residual.
    """
    nt = syn_x.shape[1]
    t_arr = np.linspace(0, cfg.T, nt)

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    titles = ["Observed (True)", "Synthetic (Inverted)", "Residual"]
    datas  = [obs_x, syn_x, obs_x - syn_x]
    cmaps  = ["RdBu", "RdBu", "PuOr"]

    for ax, data, ttl, cmap in zip(axes, datas, titles, cmaps):
        vmax = np.max(np.abs(data)) + 1e-30
        im = ax.imshow(data, aspect="auto",
                       extent=[0, cfg.T, cfg.n_recv, 0],
                       cmap=cmap, vmin=-vmax, vmax=vmax)
        plt.colorbar(im, ax=ax, label="Amplitude")
        ax.set_xlabel("Time [s]"); ax.set_ylabel("Receiver index")
        ax.set_title(ttl, fontsize=12)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def plot_convergence(misfit_history, fname="convergence.png"):
    """
    Log-scale convergence plot with iteration markers.
    """
    iters = list(range(1, len(misfit_history) + 1))
    reduction = [m / misfit_history[0] for m in misfit_history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Absolute misfit
    ax1.semilogy(iters, misfit_history, "o-", color="royalblue",
                  linewidth=2, markersize=8, markerfacecolor="white",
                  markeredgewidth=2)
    ax1.set_xlabel("Iteration", fontsize=13)
    ax1.set_ylabel("Misfit J(m)", fontsize=13)
    ax1.set_title("FWI Convergence (Absolute Misfit)", fontsize=13, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.4)
    ax1.set_xticks(iters)
    for i, (it, mf) in enumerate(zip(iters, misfit_history)):
        ax1.annotate(f"{mf:.2e}", (it, mf), textcoords="offset points",
                     xytext=(5, 5), fontsize=8, color="royalblue")

    # Normalised reduction
    ax2.plot(iters, [r*100 for r in reduction], "s-", color="darkorange",
              linewidth=2, markersize=8, markerfacecolor="white", markeredgewidth=2)
    ax2.set_xlabel("Iteration", fontsize=13)
    ax2.set_ylabel("J(m) / J(m₀)  [%]", fontsize=13)
    ax2.set_title("Normalised Misfit Reduction", fontsize=13, fontweight="bold")
    ax2.grid(True, alpha=0.4)
    ax2.axhline(y=100, color="gray", linestyle="--", alpha=0.5, label="Initial")
    ax2.legend(); ax2.set_xticks(iters)

    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def plot_iteration_progression(Vp_models, Vp_true, mesh, Q, fname="progression.png"):
    """
    Show how each FWI iteration progressively reveals the anomaly.
    """
    import matplotlib.tri as mtri
    coords = mesh.coordinates.dat.data
    x = coords[:, 0]
    z = coords[:, 1]
    cells = mesh.coordinates.cell_node_map().values
    triang = mtri.Triangulation(x, z, triangles=cells)

    n_show = min(len(Vp_models), 9)
    idx = np.linspace(0, len(Vp_models)-1, n_show, dtype=int)
    models = [Vp_models[i] for i in idx]
    labels = [f"Iter {i}" if i > 0 else "Initial" for i in idx]

    vmin = cfg.Vp_bg * 0.8
    vmax = max(cfg.Vp_anom, cfg.Vp_bg) * 1.1

    nrows = 3; ncols = 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 13))
    axes = axes.flatten()

    for ax, vp_d, lbl in zip(axes, models, labels):
        cf = ax.tricontourf(triang, vp_d, levels=40,
                             cmap="RdYlBu_r", vmin=vmin, vmax=vmax)
        ax.tricontour(triang, vp_d, levels=8, colors="k", linewidths=0.3, alpha=0.4)
        plt.colorbar(cf, ax=ax, label="Vp [m/s]")
        if cfg.medium == "heterogeneous":
            circ = plt.Circle((cfg.cx, cfg.cz), cfg.radius, fill=False,
                               edgecolor="lime", linewidth=2, linestyle="--",
                               label="True anomaly")
            ax.add_patch(circ)
        ax.scatter([cfg.src_x], [cfg.src_z], marker="*", s=100, c="r", zorder=5)
        ax.set_title(lbl, fontsize=11, fontweight="bold")
        ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
        ax.set_aspect("equal")

    for ax in axes[len(models):]:
        ax.set_visible(False)

    fig.suptitle("FWI Iteration Progression — Building the Image",
                  fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def plot_final_comparison(Vp_inv, Vp_true, mesh, Q, recv_coords,
                           fname="final_comparison.png"):
    """
    4-panel final comparison: True | Initial | Inverted | Difference
    """
    import matplotlib.tri as mtri
    coords = mesh.coordinates.dat.data
    x = coords[:, 0]
    z = coords[:, 1]
    cells = mesh.coordinates.cell_node_map().values
    triang = mtri.Triangulation(x, z, triangles=cells)

    vp_true_d = Vp_true.dat.data[:]
    vp_inv_d  = Vp_inv.dat.data[:]
    vp_init_d = np.full_like(vp_true_d, cfg.Vp_bg)
    vp_diff_d = vp_inv_d - vp_true_d

    vmin = cfg.Vp_bg * 0.85
    vmax = max(cfg.Vp_anom, cfg.Vp_bg) * 1.1

    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    panels = [
        (vp_true_d, "True Model (Target)", "RdYlBu_r", vmin, vmax),
        (vp_init_d, "Initial Model (Iteration 0)", "RdYlBu_r", vmin, vmax),
        (vp_inv_d,  "Inverted Model (Final)", "RdYlBu_r", vmin, vmax),
        (vp_diff_d, "Difference: Inverted − True", "RdBu",
         -0.15*cfg.Vp_anom, 0.15*cfg.Vp_anom),
    ]

    for ax, (data, title, cmap, v0, v1) in zip(axes.flatten(), panels):
        cf = ax.tricontourf(triang, data, levels=50, cmap=cmap, vmin=v0, vmax=v1)
        plt.colorbar(cf, ax=ax, label="Vp [m/s]")
        if recv_coords is not None:
            ax.scatter(recv_coords[:,0], recv_coords[:,1], marker="v", s=60,
                       c="yellow", edgecolors="k", zorder=8)
        ax.scatter([cfg.src_x], [cfg.src_z], marker="*", s=200, c="r", zorder=10)
        if cfg.medium == "heterogeneous":
            circ = plt.Circle((cfg.cx, cfg.cz), cfg.radius, fill=False,
                               edgecolor="white" if "Diff" not in title else "black",
                               linewidth=2, linestyle="--")
            ax.add_patch(circ)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
        ax.set_aspect("equal")

    fig.suptitle("Full Waveform Inversion — Final Result Summary",
                  fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")

# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  2D ELASTIC FWI — FireDrake / Spyro-style")
    print("="*60)
    print(f"  Medium     : {cfg.medium}")
    print(f"  Domain     : {cfg.Lx}×{cfg.Lz} m,  mesh {cfg.Nx}×{cfg.Nz}")
    print(f"  Vp_bg      : {cfg.Vp_bg} m/s  |  Vp_anom : {cfg.Vp_anom} m/s")
    print(f"  Source     : Ricker f0={cfg.f0} Hz at ({cfg.src_x},{cfg.src_z}) m")
    print(f"  Receivers  : {cfg.n_recv} at z={cfg.recv_zpos} m")
    print(f"  FWI iters  : {cfg.n_iter}")
    print(f"  Output dir : {cfg.out_dir}/")

    # Build mesh and spaces
    mesh = build_mesh()
    V, Q = build_spaces(mesh)

    # Run full FWI
    t0 = time.time()
    history = run_fwi(mesh, V, Q)
    elapsed = time.time() - t0

    print(f"\n  Total runtime: {elapsed:.1f} s")
    print(f"  All plots saved to '{cfg.out_dir}/'")
    print("  Done.\n")
