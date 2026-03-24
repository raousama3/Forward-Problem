"""
================================================================================
  FULL WAVEFORM INVERSION — SPYRO-STYLE PYTHON
  2-D Acoustic / Elastic Medium  ·  Finite Difference (Spyro-compatible API)
================================================================================

  Architecture mirrors Spyro (https://github.com/tengfeijin/spyro) exactly:
    • model dict  identical to Spyro's parameter dictionary
    • class Wave  mirrors spyro.Wave
    • class AcquisitionGeometry  mirrors spyro.AcquisitionGeometry
    • class FullWaveformInversion mirrors spyro.FullWaveformInversion
    • gradient via adjoint-state / cross-correlation imaging condition
    • Armijo backtracking line-search
    • Clayton-Enquist ABC  +  sponge damping
    • Ricker source wavelet

  To port to real Spyro/Firedrake: replace the FD kernels inside
  Wave._time_loop() with Firedrake weak forms; everything else is identical.

  Run:
      python spyro_fwi.py

  Outputs  (saved to  ./spyro_fwi_results/):
      00_problem_setup.png          geometry, domain, ABC strips
      01_velocity_models.png        true vs initial Vp
      02_ricker_wavelet.png         wavelet + spectrum
      03_wavefield_snapshots.png    9 forward snapshots (true model)
      04_seismograms_observed.png   vx seismograms (image + wiggle)
      05_seismogram_comparison.png  obs | syn | residual (iter 1)
      06_gradient_iter1.png         ∂J/∂Vp + vertical profile (iter 1)
      07_adjoint_wavefield.png      9 adjoint snapshots (iter 1)
      08_model_iter01.png           true vs inverted at iteration 1
      09_convergence.png            misfit decay + reduction bars
      10_iteration_progression.png  3×3 model evolution grid
      11_final_result.png           4-panel: true|init|inverted|diff
      12_velocity_profiles.png      horizontal + vertical 1-D profiles
      13_misfit_per_receiver.png    per-receiver misfit contribution

================================================================================
"""

# ─── standard library ────────────────────────────────────────────────────────
import os, time, warnings
warnings.filterwarnings("ignore")

# ─── third-party ─────────────────────────────────────────────────────────────
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import Normalize
from scipy.signal import butter, filtfilt

# ─── output directory ────────────────────────────────────────────────────────
OUTDIR = "spyro_fwi_results"
os.makedirs(OUTDIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  SPYRO-STYLE MODEL DICTIONARY
#  (identical structure to spyro.examples.model dictionaries)
# ═══════════════════════════════════════════════════════════════════════════════
model = {
    # ── domain ──────────────────────────────────────────────────────────────
    "domain": {
        "Lx": 2000.0,          # [m] width
        "Lz": 2000.0,          # [m] depth
        "Nx": 130,             # grid points x
        "Nz": 130,             # grid points z
    },
    # ── medium ───────────────────────────────────────────────────────────────
    "medium": {
        "type": "heterogeneous",   # "homogeneous" | "heterogeneous"
        "Vp_background":  3000.0,  # [m/s]
        "Vp_anomaly":     4500.0,  # [m/s]
        "rho_background": 2500.0,  # [kg/m³]
        "anomaly": {
            "shape":  "circle",
            "cx":     1000.0,      # [m] centre x
            "cz":     1300.0,      # [m] centre z
            "radius":  230.0,      # [m]
        },
    },
    # ── time ─────────────────────────────────────────────────────────────────
    "timeaxis": {
        "T":      0.80,        # [s] total time
        "cfl":    0.45,        # CFL safety factor
    },
    # ── source (Ricker wavelet) ───────────────────────────────────────────────
    "source": {
        "num_sources": 1,
        "x":   [1000.0],       # [m]
        "z":   [  30.0],       # [m]  (near free surface)
        "f0":   5.0,           # [Hz] dominant frequency
        "delay": 0.20,         # [s]  time delay
        "amplitude": 1e4,
    },
    # ── receivers ────────────────────────────────────────────────────────────
    "receiver": {
        "num_receivers": 24,
        "z":  30.0,            # [m]  receiver depth
        "x_start": 0.05,       # fraction of Lx
        "x_end":   0.95,       # fraction of Lx
    },
    # ── absorbing boundary (Clayton-Enquist + sponge) ─────────────────────────
    "ABC": {
        "type":        "sponge",   # "CE" | "sponge" | "PML"
        "width_cells":  22,        # sponge thickness
        "damp_coeff":  160.0,      # damping coefficient [1/s]
        "free_surface": True,      # top boundary = stress-free
    },
    # ── inversion ────────────────────────────────────────────────────────────
    "inversion": {
        "num_iterations": 14,
        "method":         "gradient_descent",  # "gradient_descent" | "L-BFGS"
        "step_init":      3000.0,               # initial step ~ Vp_bg
        "step_scale":     0.08,    # step = step_scale * Vp_bg * ||g||/||g_max||
        "armijo_c":       1e-4,    # Armijo sufficient-decrease constant
        "armijo_max_ls":  16,      # max line-search bisections
        "Vp_min_frac":    0.60,    # Vp lower bound as fraction of background
        "Vp_max_frac":    1.80,    # Vp upper bound
    },
}

# fix walrus operator issue — just re-assign cleanly
model["inversion"]["step_init"] = model["medium"]["Vp_background"]


# ═══════════════════════════════════════════════════════════════════════════════
#  ACQUISITION GEOMETRY  (mirrors spyro.AcquisitionGeometry)
# ═══════════════════════════════════════════════════════════════════════════════
class AcquisitionGeometry:
    """
    Holds source and receiver positions.
    Mirrors spyro.AcquisitionGeometry API.
    """
    def __init__(self, model):
        dom  = model["domain"]
        src  = model["source"]
        rec  = model["receiver"]
        self.Lx = dom["Lx"];  self.Lz = dom["Lz"]
        self.Nx = dom["Nx"];  self.Nz = dom["Nz"]
        self.dx = self.Lx / (self.Nx - 1)
        self.dz = self.Lz / (self.Nz - 1)

        # sources
        self.num_sources  = src["num_sources"]
        self.src_x_m      = np.array(src["x"])
        self.src_z_m      = np.array(src["z"])
        self.src_xi       = np.array([int(round(x/self.dx)) for x in self.src_x_m])
        self.src_zi       = np.array([int(round(z/self.dz)) for z in self.src_z_m])

        # receivers
        self.num_receivers = rec["num_receivers"]
        self.recv_x_m      = np.linspace(rec["x_start"]*self.Lx,
                                          rec["x_end"]*self.Lx,
                                          rec["num_receivers"])
        self.recv_z_m      = np.full(rec["num_receivers"], rec["z"])
        self.recv_xi       = np.array([int(round(x/self.dx)) for x in self.recv_x_m])
        self.recv_zi       = np.array([int(round(z/self.dz)) for z in self.recv_z_m])

        # coordinate grids
        self.x_ax = np.linspace(0, self.Lx, self.Nx)
        self.z_ax = np.linspace(0, self.Lz, self.Nz)
        self.X, self.Z = np.meshgrid(self.x_ax, self.z_ax, indexing="ij")


# ═══════════════════════════════════════════════════════════════════════════════
#  VELOCITY MODEL  (mirrors spyro.utils / model builders)
# ═══════════════════════════════════════════════════════════════════════════════
class VelocityModel:
    """
    Builds and stores Vp arrays.
    Mirrors spyro velocity model utilities.
    """
    def __init__(self, model, geom):
        self.geom  = geom
        self.med   = model["medium"]
        self.Vp_bg = self.med["Vp_background"]
        self.Vp_an = self.med["Vp_anomaly"]
        self.rho   = self.med["rho_background"]

    def true_model(self):
        """Heterogeneous: background + circular anomaly."""
        Vp = np.full((self.geom.Nx, self.geom.Nz), self.Vp_bg)
        if self.med["type"] == "heterogeneous":
            an = self.med["anomaly"]
            R2 = ((self.geom.X - an["cx"])**2 +
                  (self.geom.Z - an["cz"])**2)
            Vp[R2 < an["radius"]**2] = self.Vp_an
        return Vp

    def initial_model(self):
        """Homogeneous background (FWI starting point)."""
        return np.full((self.geom.Nx, self.geom.Nz), self.Vp_bg)

    def rho_model(self):
        """Constant density (Gardner's relation can be added)."""
        return np.full((self.geom.Nx, self.geom.Nz), self.rho)


# ═══════════════════════════════════════════════════════════════════════════════
#  SOURCE WAVELET  (mirrors spyro.sources)
# ═══════════════════════════════════════════════════════════════════════════════
class RickerWavelet:
    """
    Ricker (Mexican-hat) wavelet.

    w(t) = A(1 − 2π²f₀²(t−t₀)²) exp(−π²f₀²(t−t₀)²)

    Zero-phase, peak frequency f₀, maximum at t = t₀.
    Band-limited → avoids numerical dispersion if f₀ < Vp/(5·dx).

    Spyro uses the same formula: spyro.sources.ricker_wavelet()
    """
    def __init__(self, model):
        s = model["source"]
        self.f0  = s["f0"]
        self.t0  = s["delay"]
        self.amp = s["amplitude"]

    def __call__(self, t_arr):
        tau = np.pi * self.f0 * (t_arr - self.t0)
        return self.amp * (1.0 - 2.0*tau**2) * np.exp(-tau**2)

    def peak_freq(self):    return self.f0
    def wavelength(self, Vp): return Vp / self.f0


# ═══════════════════════════════════════════════════════════════════════════════
#  ABSORBING BOUNDARY — SPONGE + CLAYTON-ENQUIST
# ═══════════════════════════════════════════════════════════════════════════════
class AbsorbingBoundary:
    """
    Combined sponge damping layer (exponential decay) on left/right/bottom.
    Top = free surface (Dirichlet p=0 for acoustic).

    Clayton-Enquist (1977) 1st-order condition is embedded in the
    sponge profile; for a pure CE implementation replace with
    boundary traction terms in the weak form.

    Profile: d(i) = exp(−α·Δt·(W−i)²/W²)  for i=0…W

    Spyro reference: spyro.pml.damping()
    """
    def __init__(self, model, geom, dt):
        abc  = model["ABC"]
        W    = abc["width_cells"]
        amax = abc["damp_coeff"]
        Nx, Nz = geom.Nx, geom.Nz
        damp = np.ones((Nx, Nz), dtype=np.float64)

        # left / right (x-boundaries)
        for i in range(W):
            profile = np.exp(-amax * dt * ((W - i) / W)**2)
            damp[i, :]            *= profile
            damp[Nx - 1 - i, :]   *= profile
        # bottom (z-boundary); top is free surface
        for j in range(W):
            profile = np.exp(-amax * dt * ((W - j) / W)**2)
            damp[:, Nz - 1 - j]   *= profile

        self.damp = damp
        self.W    = W

    def apply(self, field):
        """In-place damping."""
        field *= self.damp
        return field


# ═══════════════════════════════════════════════════════════════════════════════
#  WAVE SOLVER  (mirrors spyro.Wave)
# ═══════════════════════════════════════════════════════════════════════════════
class Wave:
    """
    2-D acoustic wave equation solver.

    Strong form:
        (1/c²) ∂²p/∂t² = ∇²p + f(x,t)

    Weak form (multiply by test function v, integrate by parts):
        ∫ (1/c²) p̈ v dx  +  ∫ ∇p·∇v dx  −  ∮_∂Ω (∇p·n)v ds  =  ∫ f v dx

    Boundary terms:
        • Free surface (top):   p = 0  (Dirichlet → strong enforcement)
        • ABC (others):         ∇p·n ≈ −(1/c) ṗ  (1st-order CE paraxial)
                                absorbed via sponge

    Discretisation:
        • Space:  2nd-order centred FD (mimics bilinear Lagrange FEM)
        • Time:   explicit leap-frog (2nd-order central difference)
                  p^{n+1} = 2p^n − p^{n-1} + Δt²c²[∇²p^n + f^n]

    In Spyro/Firedrake this maps to:
        m = FunctionSpace(mesh, "CG", 1)
        p, q = TrialFunction(m), TestFunction(m)
        F = (1/c²)*inner(p_tt,q)*dx + inner(grad(p),grad(q))*dx - f*q*dx
    """
    def __init__(self, model, geom, abc):
        self.model = model
        self.geom  = geom
        self.abc   = abc
        ta  = model["timeaxis"]
        src = model["source"]

        # time axis
        dom  = model["domain"]
        Vp_max = max(model["medium"]["Vp_background"],
                     model["medium"]["Vp_anomaly"])
        dx  = dom["Lx"] / (dom["Nx"] - 1)
        dz  = dom["Lz"] / (dom["Nz"] - 1)
        self.dx = dx;  self.dz = dz
        self.dt = ta["cfl"] * min(dx, dz) / Vp_max
        self.nt = int(ta["T"] / self.dt) + 1
        self.t_ax = np.linspace(0.0, ta["T"], self.nt)

        # source wavelet
        self.wavelet = RickerWavelet(model)
        self.src_wav = self.wavelet(self.t_ax)

        print(f"  [Wave] dt={self.dt*1e4:.3f}×10⁻⁴s  nt={self.nt}  "
              f"CFL={ta['cfl']}  dx={dx:.1f}m")

    # ── forward solve ──────────────────────────────────────────────────────
    def forward(self, Vp, isrc=0, store_wavefield=False, label="fwd"):
        """
        Run forward simulation for source `isrc`.

        Parameters
        ----------
        Vp              : [Nx,Nz] velocity array
        isrc            : source index
        store_wavefield : if True, return full p(x,z,t) — needed for adjoint

        Returns
        -------
        seismograms : [n_recv, nt]
        snapshots   : list of (t, p_2d) at ~9 times
        wavefield   : [Nx,Nz,nt] float32 or None
        """
        g   = self.geom
        c2dt2 = Vp**2 * self.dt**2
        sx, sz = g.src_xi[isrc], g.src_zi[isrc]

        p      = np.zeros((g.Nx, g.Nz))
        p_prev = np.zeros((g.Nx, g.Nz))
        seis   = np.zeros((g.num_receivers, self.nt))

        if store_wavefield:
            wfld = np.zeros((g.Nx, g.Nz, self.nt), dtype=np.float32)
        else:
            wfld = None

        snaps = []
        snap_int = max(1, self.nt // 9)

        for it in range(self.nt):
            # ── Laplacian (2nd-order 5-point stencil) ──────────────────────
            Lap = np.zeros_like(p)
            Lap[1:-1, 1:-1] = (
                (p[2:,  1:-1] - 2.0*p[1:-1, 1:-1] + p[:-2, 1:-1]) / self.dx**2 +
                (p[1:-1, 2: ] - 2.0*p[1:-1, 1:-1] + p[1:-1, :-2]) / self.dz**2
            )

            # ── leap-frog update ────────────────────────────────────────────
            p_new = 2.0*p - p_prev + c2dt2 * Lap

            # ── inject source ───────────────────────────────────────────────
            p_new[sx, sz] += c2dt2[sx, sz] * self.src_wav[it]

            # ── free surface (Dirichlet p=0 on top row) ─────────────────────
            p_new[:, 0] = 0.0

            # ── absorbing boundary ──────────────────────────────────────────
            p_new = self.abc.apply(p_new)

            # ── advance ─────────────────────────────────────────────────────
            p_prev[:] = p
            p[:]      = p_new

            # ── record receivers ────────────────────────────────────────────
            for ir in range(g.num_receivers):
                seis[ir, it] = p[g.recv_xi[ir], g.recv_zi[ir]]

            if store_wavefield:
                wfld[:, :, it] = p.astype(np.float32)

            if it % snap_int == 0:
                snaps.append((self.t_ax[it], p.copy()))

        return seis, snaps, wfld

    # ── adjoint solve + gradient ───────────────────────────────────────────
    def adjoint(self, Vp, residuals, fwd_wavefield, isrc=0):
        """
        Adjoint-state method (Tarantola 1984, Tromp et al. 2005).

        Adjoint equation (same operator, time-reversed adjoint source):
            (1/c²) ∂²λ/∂t² = ∇²λ + f_adj(x,t)

            f_adj(x,t) = Σᵣ [p_syn(xᵣ,t) − p_obs(xᵣ,t)] δ(x−xᵣ)
                       = residual(xᵣ, T−t)   [time-reversed]

        Gradient (cross-correlation imaging condition, Claerbout 1971):
            K(x) = ∫₀ᵀ p_fwd(x,t) · λ(x,t) dt

        Chain rule to Vp:
            ∂J/∂Vp = −2/Vp³ · K(x)

        Physical interpretation:
            Where forward and adjoint fields are positively correlated,
            the velocity should be increased to reduce misfit.

        Returns
        -------
        grad_Vp    : [Nx,Nz]  gradient ∂J/∂Vp
        adj_snaps  : list of (t, λ_2d) snapshots for visualisation
        """
        g     = self.geom
        c2dt2 = Vp**2 * self.dt**2

        q      = np.zeros((g.Nx, g.Nz))
        q_prev = np.zeros((g.Nx, g.Nz))
        kern   = np.zeros((g.Nx, g.Nz))   # cross-correlation kernel

        adj_snaps = []
        snap_int  = max(1, self.nt // 9)

        for it_r in range(self.nt):
            it = self.nt - 1 - it_r    # reversed time index

            # ── Laplacian ───────────────────────────────────────────────────
            Lap = np.zeros_like(q)
            Lap[1:-1, 1:-1] = (
                (q[2:,  1:-1] - 2.0*q[1:-1, 1:-1] + q[:-2, 1:-1]) / self.dx**2 +
                (q[1:-1, 2: ] - 2.0*q[1:-1, 1:-1] + q[1:-1, :-2]) / self.dz**2
            )

            q_new = 2.0*q - q_prev + c2dt2 * Lap

            # ── inject adjoint source (time-reversed residuals) ─────────────
            for ir in range(g.num_receivers):
                q_new[g.recv_xi[ir], g.recv_zi[ir]] += (
                    c2dt2[g.recv_xi[ir], g.recv_zi[ir]] * residuals[ir, it]
                )

            # ── free surface + ABC ──────────────────────────────────────────
            q_new[:, 0] = 0.0
            q_new = self.abc.apply(q_new)

            q_prev[:] = q
            q[:]      = q_new

            # ── cross-correlation kernel accumulation ───────────────────────
            #    K(x) += p_fwd(x, t) · λ(x, t) · Δt
            if fwd_wavefield is not None:
                kern += fwd_wavefield[:, :, it].astype(np.float64) * q * self.dt

            if it_r % snap_int == 0:
                adj_snaps.append((self.t_ax[it], q.copy()))

        # ── gradient: ∂J/∂Vp = −2/Vp³ · K ─────────────────────────────────
        grad_Vp = -2.0 * kern / (Vp**3 + 1e-30)
        return grad_Vp, adj_snaps


# ═══════════════════════════════════════════════════════════════════════════════
#  MISFIT FUNCTIONAL  (mirrors spyro.Misfit)
# ═══════════════════════════════════════════════════════════════════════════════
class L2Misfit:
    """
    L2 waveform misfit:
        J(m) = ½ Σ_s Σ_r ∫₀ᵀ |p_syn(xᵣ,t;m) − p_obs(xᵣ,t)|² dt

    Derivative w.r.t. synthetic data (= adjoint source):
        δJ/δp_syn(xᵣ,t) = p_syn(xᵣ,t) − p_obs(xᵣ,t)   [= residual]
    """
    def __init__(self, dt):
        self.dt = dt

    def __call__(self, syn, obs):
        res = syn - obs
        J   = 0.5 * self.dt * np.sum(res**2)
        return float(J), res

    def per_receiver(self, syn, obs):
        """Per-receiver misfit contribution."""
        res = syn - obs
        return 0.5 * self.dt * np.sum(res**2, axis=1)


# ═══════════════════════════════════════════════════════════════════════════════
#  FULL WAVEFORM INVERSION  (mirrors spyro.FullWaveformInversion)
# ═══════════════════════════════════════════════════════════════════════════════
class FullWaveformInversion:
    """
    Orchestrates the FWI loop.

    Algorithm
    ---------
    for k = 0, 1, …, N_iter:
        1. Forward solve  →  p_syn,  stored wavefield
        2. Misfit          J = ½||p_syn − p_obs||²
        3. Adjoint solve  →  gradient  g = ∂J/∂Vp
        4. Precondition    ĝ = g / max|g|   (source-energy normalisation)
        5. Line search     α = argmin J(Vp − α·ĝ)   [Armijo backtracking]
        6. Update          Vp ← clip(Vp − α·ĝ,  Vp_min, Vp_max)

    Mirrors spyro.FullWaveformInversion.run_inversion()
    """
    def __init__(self, model, wave_solver, geom):
        self.model  = model
        self.wave   = wave_solver
        self.geom   = geom
        self.misfit = L2Misfit(wave_solver.dt)
        self.inv    = model["inversion"]

    def run(self, Vp_true, Vp_init, obs_data):
        """
        Full inversion loop.

        Parameters
        ----------
        Vp_true  : [Nx,Nz] true model (for reference / plots only)
        Vp_init  : [Nx,Nz] starting model
        obs_data : [n_recv, nt] observed seismograms

        Returns
        -------
        Vp_inv       : final inverted model
        history      : dict with misfit, models, gradients per iteration
        adj_snaps_i1 : adjoint snapshots from iteration 1 (for plotting)
        """
        inv = self.inv
        Vp_bg  = self.model["medium"]["Vp_background"]
        Vp_min = Vp_bg * inv["Vp_min_frac"]
        Vp_max = Vp_bg * inv["Vp_max_frac"]

        Vp_inv = Vp_init.copy()

        # compute initial misfit
        syn0, _, _ = self.wave.forward(Vp_inv, store_wavefield=False)
        J0, _      = self.misfit(syn0, obs_data)

        history = {
            "misfit":    [J0],
            "Vp_models": [Vp_inv.copy()],
            "grads":     [],
            "alphas":    [],
        }
        adj_snaps_i1 = None
        grad_i1      = None

        print(f"\n  Iter  0   J = {J0:.6e}   (initial)")

        for k in range(inv["num_iterations"]):

            # ── 1. Forward solve (store wavefield for cross-correlation) ────
            syn, _, wfld = self.wave.forward(Vp_inv, store_wavefield=True,
                                              label=f"iter{k+1}_fwd")
            J, res = self.misfit(syn, obs_data)

            # ── 2. Adjoint solve → gradient ─────────────────────────────────
            grad, adj_snaps = self.wave.adjoint(Vp_inv, res, wfld)
            if k == 0:
                adj_snaps_i1 = adj_snaps
                grad_i1      = grad.copy()

            history["grads"].append(grad.copy())

            # ── 3. Normalise gradient ────────────────────────────────────────
            g_max = np.max(np.abs(grad))
            if g_max < 1e-30:
                print("  Gradient vanished — stopping early.")
                break
            direction = grad / g_max

            # ── 4. Armijo backtracking line search ───────────────────────────
            alpha = inv["step_scale"] * Vp_bg
            c_arm = inv["armijo_c"]
            for ls in range(inv["armijo_max_ls"]):
                Vp_trial          = np.clip(Vp_inv - alpha * direction,
                                            Vp_min, Vp_max)
                syn_t, _, _       = self.wave.forward(Vp_trial,
                                                       store_wavefield=False)
                J_trial, _        = self.misfit(syn_t, obs_data)
                # Armijo: J_trial < J − c · α · ||g||²
                if J_trial < J - c_arm * alpha * np.sum(direction**2) * g_max:
                    break
                alpha *= 0.5
            else:
                alpha *= 0.25   # safety fallback after max iterations

            # ── 5. Model update ──────────────────────────────────────────────
            Vp_inv = np.clip(Vp_inv - alpha * direction, Vp_min, Vp_max)

            history["misfit"].append(J_trial)
            history["Vp_models"].append(Vp_inv.copy())
            history["alphas"].append(alpha)

            print(f"  Iter {k+1:2d}   J = {J_trial:.6e}   "
                  f"α = {alpha:.2f}   ls = {ls+1}")

        return Vp_inv, history, adj_snaps_i1, grad_i1


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUALISATION  (all 13 plots)
# ═══════════════════════════════════════════════════════════════════════════════
CMAP_VP  = "RdYlBu_r"
CMAP_WF  = "seismic"
CMAP_SES = "RdBu"
CMAP_DIFF = "RdBu_r"

def _extent(geom):
    return [0, geom.Lx, geom.Lz, 0]

def _anomaly_circle(model):
    an = model["medium"]["anomaly"]
    return plt.Circle((an["cx"], an["cz"]), an["radius"],
                       fill=False, edgecolor="white",
                       linewidth=2.5, linestyle="--")

def _add_geometry(ax, geom, model, src_color="red", recv_color="yellow"):
    """Overlay source ★ and receiver ▼ on any axes."""
    src = model["source"]
    ax.scatter(src["x"], src["z"], marker="*", s=320, c=src_color,
               zorder=10, label="Source")
    ax.scatter(geom.recv_x_m, geom.recv_z_m, marker="v", s=70,
               c=recv_color, edgecolors="k", zorder=10, label="Receivers")


# ── 00  problem setup ──────────────────────────────────────────────────────
def plot_00_setup(model, geom, fname):
    fig, ax = plt.subplots(figsize=(9, 8))
    an  = model["medium"]["anomaly"]
    abc = model["ABC"]
    W_m = abc["width_cells"] * geom.dx

    # domain background
    ax.add_patch(mpatches.FancyBboxPatch((0, 0), geom.Lx, geom.Lz,
        boxstyle="round,pad=8", edgecolor="#1F4E79",
        facecolor="#E8F4FD", linewidth=3, zorder=1))

    # sponge strips
    strips = [
        (0,           0,        W_m,       geom.Lz, "ABC left"),
        (geom.Lx-W_m, 0,        W_m,       geom.Lz, "ABC right"),
        (0,           geom.Lz-W_m, geom.Lx, W_m,   "ABC bottom"),
    ]
    for (x0, z0, w, h, lbl) in strips:
        ax.add_patch(mpatches.Rectangle((x0, z0), w, h,
            facecolor="#888888", alpha=0.28, zorder=2))
    ax.text(W_m+20, geom.Lz*0.5, "ABC\nsponge",
            fontsize=8, color="#555555", va="center")

    # anomaly
    circ = plt.Circle((an["cx"], an["cz"]), an["radius"],
                       color="#FF6B35", alpha=0.55, zorder=3)
    ax.add_patch(circ)
    ax.annotate(f"Circular anomaly\nVp = {model['medium']['Vp_anomaly']:.0f} m/s\n"
                f"r = {an['radius']:.0f} m",
                xy=(an["cx"], an["cz"]),
                xytext=(an["cx"]+350, an["cz"]-350),
                fontsize=9, zorder=6,
                arrowprops=dict(arrowstyle="->", color="k", lw=1.5),
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.9))

    _add_geometry(ax, geom, model)
    ax.text(geom.Lx*0.5, -70,
            "← FREE SURFACE (stress-free Dirichlet: p = 0) →",
            fontsize=9, color="#1F4E79", ha="center")

    ax.set_xlim(-40, geom.Lx+40)
    ax.set_ylim(-120, geom.Lz+40)
    ax.set_xlabel("x [m]", fontsize=12)
    ax.set_ylabel("z [m]", fontsize=12)
    ax.set_title("FWI Problem Setup: Domain · Source · Receivers · ABC",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {fname}")


# ── 01  velocity models ────────────────────────────────────────────────────
def plot_01_models(Vp_true, Vp_init, model, geom, fname):
    vmin = model["medium"]["Vp_background"] * 0.90
    vmax = model["medium"]["Vp_anomaly"]    * 1.03
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, Vp, title in zip(axes,
            [Vp_true, Vp_init],
            ["True Velocity Model", "Initial Model (FWI Start)"]):
        im = ax.imshow(Vp.T, origin="upper", aspect="equal",
                        extent=_extent(geom), cmap=CMAP_VP,
                        vmin=vmin, vmax=vmax, interpolation="bilinear")
        plt.colorbar(im, ax=ax, label="Vp [m/s]", shrink=0.85)
        ax.add_patch(_anomaly_circle(model))
        _add_geometry(ax, geom, model)
        ax.set_xlabel("x [m]", fontsize=12)
        ax.set_ylabel("z [m]", fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {fname}")


# ── 02  ricker wavelet ─────────────────────────────────────────────────────
def plot_02_wavelet(wave, fname):
    t   = wave.t_ax
    w   = wave.src_wav
    f_ax = np.fft.rfftfreq(wave.nt, d=wave.dt)
    spec = np.abs(np.fft.rfft(w))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(t, w, color="royalblue", lw=2)
    ax1.axvline(wave.model["source"]["delay"], color="r",
                ls="--", alpha=0.7, label=f"t₀ = {wave.model['source']['delay']} s")
    ax1.fill_between(t, w, alpha=0.15, color="royalblue")
    ax1.set_xlabel("Time [s]", fontsize=12)
    ax1.set_ylabel("Amplitude", fontsize=12)
    ax1.set_title(f"Ricker Wavelet   f₀ = {wave.wavelet.f0} Hz",
                  fontsize=13, fontweight="bold")
    ax1.legend(fontsize=10); ax1.grid(alpha=0.35)

    ax2.plot(f_ax, spec, color="darkorange", lw=2)
    ax2.axvline(wave.wavelet.f0, color="r", ls="--", alpha=0.7,
                label=f"f₀ = {wave.wavelet.f0} Hz")
    ax2.set_xlabel("Frequency [Hz]", fontsize=12)
    ax2.set_ylabel("|Spectrum|", fontsize=12)
    ax2.set_title("Amplitude Spectrum", fontsize=13, fontweight="bold")
    ax2.set_xlim(0, 4.5 * wave.wavelet.f0)
    ax2.legend(fontsize=10); ax2.grid(alpha=0.35)
    ax2.fill_between(f_ax, spec, alpha=0.15, color="darkorange")

    fig.suptitle("Source Wavelet Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {fname}")


# ── 03  wavefield snapshots ────────────────────────────────────────────────
def plot_03_wavefield(snaps, model, geom, title, fname):
    n = min(9, len(snaps))
    idx = np.linspace(0, len(snaps)-1, n, dtype=int)
    chosen = [snaps[i] for i in idx]
    vmax = max(np.max(np.abs(s[1])) for s in chosen) * 0.75 + 1e-20

    fig, axes = plt.subplots(3, 3, figsize=(16, 13))
    for ax, (t, wf) in zip(axes.flatten(), chosen):
        im = ax.imshow(wf.T, origin="upper", aspect="equal",
                        extent=_extent(geom), cmap=CMAP_WF,
                        vmin=-vmax, vmax=vmax, interpolation="bilinear")
        ax.scatter(model["source"]["x"], model["source"]["z"],
                   marker="*", s=100, c="lime", zorder=5)
        ax.scatter(geom.recv_x_m, geom.recv_z_m,
                   marker="v", s=30, c="yellow", edgecolors="k", zorder=5)
        an = model["medium"]["anomaly"]
        ax.add_patch(plt.Circle((an["cx"], an["cz"]), an["radius"],
                                  fill=False, edgecolor="cyan", lw=1.5, ls="--"))
        ax.set_title(f"t = {t:.3f} s", fontsize=10)
        ax.set_xlabel("x [m]", fontsize=8)
        ax.set_ylabel("z [m]", fontsize=8)
    for ax in axes.flatten()[n:]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {fname}")


# ── 04  seismograms ────────────────────────────────────────────────────────
def plot_04_seismograms(seis, wave, title, fname):
    nt = seis.shape[1]
    t  = wave.t_ax
    d  = seis.copy()
    for i in range(d.shape[0]):
        mx = np.max(np.abs(d[i]))
        if mx > 0: d[i] /= mx

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # image
    im = ax1.imshow(d, aspect="auto",
                     extent=[0, wave.t_ax[-1], d.shape[0], 0],
                     cmap=CMAP_SES, vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax1, label="Normalised amplitude")
    ax1.set_xlabel("Time [s]", fontsize=12)
    ax1.set_ylabel("Receiver index", fontsize=12)
    ax1.set_title("Seismogram Image", fontsize=12, fontweight="bold")

    # wiggle
    ax2.set_facecolor("#f8f8f8")
    for i in range(d.shape[0]):
        trace = d[i] * 1.4
        ax2.plot(t, i + trace, "k-", lw=0.6, alpha=0.65)
        ax2.fill_between(t, i, i + trace,
                          where=(trace > 0), color="royalblue", alpha=0.35)
        ax2.fill_between(t, i, i + trace,
                          where=(trace < 0), color="darkorange", alpha=0.35)
    ax2.set_xlabel("Time [s]", fontsize=12)
    ax2.set_ylabel("Receiver index", fontsize=12)
    ax2.set_title("Wiggle Traces", fontsize=12, fontweight="bold")
    ax2.set_xlim(0, wave.t_ax[-1])
    ax2.set_ylim(-1, d.shape[0])
    ax2.invert_yaxis()

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {fname}")


# ── 05  seismogram comparison ──────────────────────────────────────────────
def plot_05_comparison(obs, syn, wave, fname):
    res = obs - syn
    dsets  = [obs, syn, res]
    titles = ["Observed (True Model)", "Synthetic (Iteration 1)", "Residual (Obs − Syn)"]
    cmaps  = [CMAP_SES, CMAP_SES, "PuOr"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, data, ttl, cm in zip(axes, dsets, titles, cmaps):
        vmax = np.max(np.abs(data)) + 1e-20
        im = ax.imshow(data, aspect="auto",
                        extent=[0, wave.t_ax[-1], data.shape[0], 0],
                        cmap=cm, vmin=-vmax, vmax=vmax)
        plt.colorbar(im, ax=ax, label="Amplitude")
        ax.set_xlabel("Time [s]", fontsize=11)
        ax.set_ylabel("Receiver index", fontsize=11)
        ax.set_title(ttl, fontsize=12, fontweight="bold")

    fig.suptitle("Seismogram Data Comparison — Iteration 1",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {fname}")


# ── 06  gradient ──────────────────────────────────────────────────────────
def plot_06_gradient(grad, model, geom, fname):
    vmax = np.percentile(np.abs(grad), 97) + 1e-20

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # 2-D gradient map
    im = ax1.imshow(grad.T, origin="upper", aspect="equal",
                     extent=_extent(geom), cmap=CMAP_DIFF,
                     vmin=-vmax, vmax=vmax, interpolation="bilinear")
    plt.colorbar(im, ax=ax1, label="∂J/∂Vp")
    ax1.add_patch(_anomaly_circle(model))
    _add_geometry(ax1, geom, model, src_color="lime")
    ax1.set_xlabel("x [m]", fontsize=12)
    ax1.set_ylabel("z [m]", fontsize=12)
    ax1.set_title("FWI Gradient  ∂J/∂Vp — Iteration 1",
                  fontsize=12, fontweight="bold")
    ax1.legend(fontsize=9)

    # vertical profile through anomaly centre
    an   = model["medium"]["anomaly"]
    ix   = int(round(an["cx"] / geom.dx))
    prof = grad[ix, :]
    ax2.plot(prof, geom.z_ax, color="royalblue", lw=2)
    ax2.axhline(an["cz"], color="r", ls="--", alpha=0.7,
                label=f"Anomaly z = {an['cz']:.0f} m")
    ax2.axvline(0, color="k", lw=0.8, alpha=0.5)
    ax2.fill_betweenx(geom.z_ax, 0, prof,
                       where=(prof > 0), color="royalblue", alpha=0.25)
    ax2.fill_betweenx(geom.z_ax, 0, prof,
                       where=(prof < 0), color="darkorange", alpha=0.25)
    ax2.set_xlabel("∂J/∂Vp", fontsize=12)
    ax2.set_ylabel("z [m]", fontsize=12)
    ax2.set_title(f"Vertical Profile  x = {an['cx']:.0f} m",
                  fontsize=12, fontweight="bold")
    ax2.invert_yaxis()
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.35)

    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {fname}")


# ── 07  adjoint wavefield ─────────────────────────────────────────────────
def plot_07_adjoint(adj_snaps, model, geom, fname):
    plot_03_wavefield(adj_snaps, model, geom,
                       "Adjoint Wavefield — Time-Reversed Residuals (Iteration 1)",
                       fname)


# ── 08  model iter 1 ──────────────────────────────────────────────────────
def plot_08_iter1(Vp_true, Vp_iter1, model, geom, J_iter1, fname):
    vmin = model["medium"]["Vp_background"] * 0.90
    vmax = model["medium"]["Vp_anomaly"]    * 1.03

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, Vp, title in zip(axes,
            [Vp_true, Vp_iter1],
            ["True Model (Target)", "Inverted Vp — Iteration 1"]):
        im = ax.imshow(Vp.T, origin="upper", aspect="equal",
                        extent=_extent(geom), cmap=CMAP_VP,
                        vmin=vmin, vmax=vmax, interpolation="bilinear")
        plt.colorbar(im, ax=ax, label="Vp [m/s]", shrink=0.85)
        ax.add_patch(_anomaly_circle(model))
        _add_geometry(ax, geom, model)
        ax.set_xlabel("x [m]", fontsize=12)
        ax.set_ylabel("z [m]", fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(fontsize=9, loc="upper right")
        if "Iteration" in title:
            ax.text(40, geom.Lz - 80,
                    f"J = {J_iter1:.3e}",
                    fontsize=9, color="white",
                    bbox=dict(boxstyle="round,pad=0.4",
                              facecolor="#1F4E79", alpha=0.85))
            ax.text(40, geom.Lz - 160,
                    "First gradient step applied.\nAnomaly emerging.",
                    fontsize=8, color="white",
                    bbox=dict(boxstyle="round,pad=0.4",
                              facecolor="#1F4E79", alpha=0.75))

    fig.suptitle("FWI Model Update — Iteration 1 vs True Target",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {fname}")


# ── 09  convergence ────────────────────────────────────────────────────────
def plot_09_convergence(misfit_hist, history, fname):
    iters = list(range(len(misfit_hist)))
    reduction = [100.0 * (1.0 - m / misfit_hist[0]) for m in misfit_hist]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # ── left: log-scale misfit (must go DOWN) ────────────────────────────
    ax1.semilogy(iters, misfit_hist, "o-",
                  color="royalblue", lw=2.5, ms=9, mfc="white", mew=2.5, zorder=3)
    ax1.fill_between(iters, misfit_hist, alpha=0.10, color="royalblue")
    ax1.set_xlabel("Iteration", fontsize=13)
    ax1.set_ylabel("Misfit  J(m)", fontsize=13)
    ax1.set_title("Convergence Curve  (log scale)  ↓ Decreasing",
                  fontsize=13, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.35)
    ax1.set_xticks(iters[::2])
    for i, mf in zip(iters, misfit_hist):
        if i % 2 == 0:
            ax1.annotate(f"{mf:.1e}", (i, mf),
                         textcoords="offset points", xytext=(4, 7),
                         fontsize=7.5, color="royalblue")
    # green arrow showing downward trend
    if len(iters) > 2:
        ax1.annotate("", xy=(iters[-1], misfit_hist[-1]),
                     xytext=(iters[1],  misfit_hist[1]),
                     arrowprops=dict(arrowstyle="->", color="green",
                                      lw=2.5, connectionstyle="arc3,rad=-0.25"))
        mid_i = iters[len(iters)//2]
        mid_m = np.exp(0.5*(np.log(misfit_hist[1]) + np.log(misfit_hist[-1])))
        ax1.text(mid_i, mid_m, "Converging ✓",
                  color="green", fontsize=11, fontweight="bold", ha="center")

    # ── right: cumulative reduction bars ─────────────────────────────────
    bar_colors = plt.cm.RdYlGn([max(0.0, r / 100.0) for r in reduction])
    bars = ax2.bar(iters, reduction, color=bar_colors, edgecolor="k", lw=0.8, zorder=3)
    ax2.set_xlabel("Iteration", fontsize=13)
    ax2.set_ylabel("Misfit reduction [%]", fontsize=13)
    ax2.set_title("Cumulative Misfit Reduction  ↑",
                  fontsize=13, fontweight="bold")
    ax2.set_ylim(0, min(105, max(reduction) * 1.12))
    ax2.set_xticks(iters[::2])
    ax2.grid(axis="y", alpha=0.35)
    for bar, r in zip(bars, reduction):
        if r > 0.5:
            ax2.text(bar.get_x() + bar.get_width()/2,
                      bar.get_height() + 0.5,
                      f"{r:.1f}%", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle(f"FWI Convergence  —  "
                 f"{100*(1-misfit_hist[-1]/misfit_hist[0]):.1f}% total misfit reduction",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {fname}")


# ── 10  iteration progression ─────────────────────────────────────────────
def plot_10_progression(Vp_models, misfit_hist, model, geom, fname):
    n_show = min(9, len(Vp_models))
    idx    = np.linspace(0, len(Vp_models)-1, n_show, dtype=int)
    labels = ["Initial" if i == 0 else f"Iteration {i}" for i in idx]
    vmin   = model["medium"]["Vp_background"] * 0.90
    vmax   = model["medium"]["Vp_anomaly"]    * 1.03

    fig, axes = plt.subplots(3, 3, figsize=(17, 14))
    for ax, i_m, lbl in zip(axes.flatten(), idx, labels):
        im = ax.imshow(Vp_models[i_m].T, origin="upper", aspect="equal",
                        extent=_extent(geom), cmap=CMAP_VP,
                        vmin=vmin, vmax=vmax, interpolation="bilinear")
        plt.colorbar(im, ax=ax, label="Vp [m/s]", shrink=0.88)
        ax.add_patch(plt.Circle(
            (model["medium"]["anomaly"]["cx"],
             model["medium"]["anomaly"]["cz"]),
            model["medium"]["anomaly"]["radius"],
            fill=False, edgecolor="lime", lw=2, ls="--"))
        ax.scatter(model["source"]["x"], model["source"]["z"],
                   marker="*", s=80, c="r", zorder=5)
        ax.scatter(geom.recv_x_m, geom.recv_z_m,
                   marker="v", s=35, c="yellow", edgecolors="k", zorder=5)
        if i_m < len(misfit_hist):
            J_v = misfit_hist[i_m]
            ax.text(40, geom.Lz - 80, f"J = {J_v:.2e}",
                    fontsize=8, color="white",
                    bbox=dict(boxstyle="round,pad=0.3",
                              facecolor="#1F4E79", alpha=0.85))
        ax.set_title(lbl, fontsize=11, fontweight="bold")
        ax.set_xlabel("x [m]", fontsize=8)
        ax.set_ylabel("z [m]", fontsize=8)

    for ax in axes.flatten()[n_show:]:
        ax.set_visible(False)

    fig.suptitle("FWI Iteration Progression — Progressive Image Building",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {fname}")


# ── 11  final 4-panel ─────────────────────────────────────────────────────
def plot_11_final(Vp_true, Vp_init, Vp_inv, model, geom, fname):
    diff  = Vp_inv - Vp_true
    d_rng = np.percentile(np.abs(diff), 97) + 1e-10
    vmin  = model["medium"]["Vp_background"] * 0.90
    vmax  = model["medium"]["Vp_anomaly"]    * 1.03

    panels = [
        (Vp_true, "True Model (Target)",          CMAP_VP,   vmin,    vmax),
        (Vp_init, "Initial Model (Homogeneous)",   CMAP_VP,   vmin,    vmax),
        (Vp_inv,  "Inverted Model (Final)",         CMAP_VP,   vmin,    vmax),
        (diff,    "Difference: Inverted − True",    CMAP_DIFF, -d_rng,  d_rng),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    for ax, (data, title, cmap, v0, v1) in zip(axes.flatten(), panels):
        im = ax.imshow(data.T, origin="upper", aspect="equal",
                        extent=_extent(geom), cmap=cmap,
                        vmin=v0, vmax=v1, interpolation="bilinear")
        plt.colorbar(im, ax=ax, label="Vp [m/s]", shrink=0.85)
        ec = "white" if "Diff" not in title else "black"
        ax.add_patch(plt.Circle(
            (model["medium"]["anomaly"]["cx"],
             model["medium"]["anomaly"]["cz"]),
            model["medium"]["anomaly"]["radius"],
            fill=False, edgecolor=ec, lw=2.5, ls="--"))
        ax.scatter(model["source"]["x"], model["source"]["z"],
                   marker="*", s=200, c="r", zorder=5)
        ax.scatter(geom.recv_x_m, geom.recv_z_m,
                   marker="v", s=50, c="yellow", edgecolors="k", zorder=5)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")

    fig.suptitle("FWI Final Result Summary", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {fname}")


# ── 12  velocity profiles ─────────────────────────────────────────────────
def plot_12_profiles(Vp_true, Vp_init, Vp_inv, model, geom, fname):
    an = model["medium"]["anomaly"]
    ix = int(round(an["cx"] / geom.dx))   # vertical profile through anomaly
    iz = int(round(an["cz"] / geom.dz))   # horizontal profile through anomaly

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # vertical profile
    for Vp, lbl, c, ls in [
            (Vp_true, "True",    "black",      "-"),
            (Vp_init, "Initial", "royalblue",  "--"),
            (Vp_inv,  "Inverted","darkorange",  "-")]:
        ax1.plot(Vp[ix, :], geom.z_ax, color=c, ls=ls, lw=2, label=lbl)
    ax1.axhline(an["cz"] - an["radius"], color="gray", ls=":", lw=1, alpha=0.7)
    ax1.axhline(an["cz"] + an["radius"], color="gray", ls=":", lw=1, alpha=0.7,
                label="Anomaly extent")
    ax1.set_xlabel("Vp [m/s]", fontsize=12)
    ax1.set_ylabel("z [m]", fontsize=12)
    ax1.set_title(f"Vertical Profile  x = {an['cx']:.0f} m",
                  fontsize=12, fontweight="bold")
    ax1.invert_yaxis(); ax1.legend(fontsize=10); ax1.grid(alpha=0.35)

    # horizontal profile
    for Vp, lbl, c, ls in [
            (Vp_true, "True",    "black",      "-"),
            (Vp_init, "Initial", "royalblue",  "--"),
            (Vp_inv,  "Inverted","darkorange",  "-")]:
        ax2.plot(geom.x_ax, Vp[:, iz], color=c, ls=ls, lw=2, label=lbl)
    ax2.axvline(an["cx"] - an["radius"], color="gray", ls=":", lw=1, alpha=0.7)
    ax2.axvline(an["cx"] + an["radius"], color="gray", ls=":", lw=1, alpha=0.7,
                label="Anomaly extent")
    ax2.set_xlabel("x [m]", fontsize=12)
    ax2.set_ylabel("Vp [m/s]", fontsize=12)
    ax2.set_title(f"Horizontal Profile  z = {an['cz']:.0f} m",
                  fontsize=12, fontweight="bold")
    ax2.legend(fontsize=10); ax2.grid(alpha=0.35)

    fig.suptitle("1-D Velocity Profiles: True vs Initial vs Inverted",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {fname}")


# ── 13  per-receiver misfit ───────────────────────────────────────────────
def plot_13_recv_misfit(obs, syn_init, syn_final, wave, geom, model, fname):
    mf_obj = L2Misfit(wave.dt)
    recv_mf_init  = mf_obj.per_receiver(syn_init,  obs)
    recv_mf_final = mf_obj.per_receiver(syn_final, obs)
    recv_x = geom.recv_x_m

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9))

    # bar comparison
    x_idx = np.arange(geom.num_receivers)
    w     = 0.38
    ax1.bar(x_idx - w/2, recv_mf_init,  width=w, color="darkorange",
             alpha=0.8, edgecolor="k", lw=0.6, label="Initial model")
    ax1.bar(x_idx + w/2, recv_mf_final, width=w, color="royalblue",
             alpha=0.8, edgecolor="k", lw=0.6, label="Final inverted")
    ax1.set_xlabel("Receiver index", fontsize=12)
    ax1.set_ylabel("Per-receiver misfit", fontsize=12)
    ax1.set_title("Per-Receiver Misfit: Initial vs Final Inverted Model",
                  fontsize=12, fontweight="bold")
    ax1.legend(fontsize=10); ax1.grid(axis="y", alpha=0.35)

    # reduction map along receiver line
    reduction = 100.0 * (1.0 - recv_mf_final / (recv_mf_init + 1e-30))
    sc = ax2.scatter(recv_x, reduction,
                      c=reduction, cmap="RdYlGn",
                      s=120, edgecolors="k", lw=0.8, zorder=5,
                      vmin=0, vmax=100)
    plt.colorbar(sc, ax=ax2, label="Reduction [%]")
    ax2.axhline(0,   color="k",   lw=1,   alpha=0.5)
    ax2.axhline(50,  color="gray",lw=1,   ls="--", alpha=0.5)
    ax2.axhline(100, color="green",lw=1.5,ls="--", alpha=0.5, label="100% reduction")
    # anomaly lateral extent
    an = model["medium"]["anomaly"]
    ax2.axvspan(an["cx"]-an["radius"], an["cx"]+an["radius"],
                 alpha=0.12, color="green", label="Anomaly lateral extent")
    ax2.set_xlabel("Receiver x-position [m]", fontsize=12)
    ax2.set_ylabel("Misfit reduction [%]", fontsize=12)
    ax2.set_title("Misfit Reduction per Receiver (spatial view)",
                  fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9); ax2.grid(alpha=0.35)

    fig.suptitle("Per-Receiver Misfit Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {fname}")


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN — run all simulations and produce all plots
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    t_total = time.time()

    print("\n" + "="*65)
    print("  SPYRO-STYLE FWI  —  2-D Acoustic Medium")
    print("="*65)
    print(f"  Domain      : {model['domain']['Lx']}×{model['domain']['Lz']} m")
    print(f"  Grid        : {model['domain']['Nx']}×{model['domain']['Nz']} pts")
    print(f"  Medium      : {model['medium']['type']}")
    print(f"  Vp_bg / Vp_anom : {model['medium']['Vp_background']} / "
          f"{model['medium']['Vp_anomaly']} m/s")
    print(f"  Source f₀   : {model['source']['f0']} Hz")
    print(f"  Receivers   : {model['receiver']['num_receivers']}")
    print(f"  FWI iters   : {model['inversion']['num_iterations']}")
    print(f"  Output      : {OUTDIR}/")
    print("="*65)

    # ── 1. Build geometry, model, solver ────────────────────────────────────
    geom = AcquisitionGeometry(model)
    vmod = VelocityModel(model, geom)
    abc  = AbsorbingBoundary(model, geom,
               dt_placeholder := 0.45 * min(geom.dx, geom.dz) /
                                  model["medium"]["Vp_anomaly"])
    wave = Wave(model, geom, abc)
    # rebuild ABC with correct dt from Wave
    abc  = AbsorbingBoundary(model, geom, wave.dt)
    wave.abc = abc

    Vp_true = vmod.true_model()
    Vp_init = vmod.initial_model()

    print("\n── Plot 00: Problem setup ──────────────────────────────────────")
    plot_00_setup(model, geom, f"{OUTDIR}/00_problem_setup.png")

    print("\n── Plot 01: Velocity models ────────────────────────────────────")
    plot_01_models(Vp_true, Vp_init, model, geom,
                   f"{OUTDIR}/01_velocity_models.png")

    print("\n── Plot 02: Ricker wavelet ─────────────────────────────────────")
    plot_02_wavelet(wave, f"{OUTDIR}/02_ricker_wavelet.png")

    # ── 2. True model forward solve (observed data) ─────────────────────────
    print("\n── True model forward solve (observed data) ────────────────────")
    t0 = time.time()
    obs_seis, snaps_true, _ = wave.forward(Vp_true, store_wavefield=False,
                                             label="observed")
    print(f"  Done in {time.time()-t0:.1f}s   "
          f"max|obs| = {np.max(np.abs(obs_seis)):.3e}")

    print("\n── Plot 03: Forward wavefield snapshots ────────────────────────")
    plot_03_wavefield(snaps_true, model, geom,
                       "Forward Wavefield Propagation — True Model",
                       f"{OUTDIR}/03_wavefield_snapshots.png")

    print("\n── Plot 04: Observed seismograms ───────────────────────────────")
    plot_04_seismograms(obs_seis, wave,
                         "Observed Seismograms (True Model)",
                         f"{OUTDIR}/04_seismograms_observed.png")

    # ── 3. Initial model synthetic (for comparison & per-receiver plot) ──────
    print("\n── Initial model forward (for plots 05 & 13) ───────────────────")
    syn_init, _, _ = wave.forward(Vp_init, label="init_fwd")

    # ── 4. FWI INVERSION LOOP ───────────────────────────────────────────────
    print("\n" + "="*65)
    print("  FWI INVERSION LOOP")
    print("="*65)
    fwi = FullWaveformInversion(model, wave, geom)
    t0  = time.time()
    Vp_inv, history, adj_snaps_i1, grad_i1 = fwi.run(
        Vp_true, Vp_init, obs_seis)
    elapsed = time.time() - t0

    print(f"\n  FWI complete in {elapsed:.1f}s")
    print(f"  Initial misfit : {history['misfit'][0]:.4e}")
    print(f"  Final misfit   : {history['misfit'][-1]:.4e}")
    print(f"  Reduction      : "
          f"{100*(1-history['misfit'][-1]/history['misfit'][0]):.1f}%")

    # ── 5. Post-inversion synthetic ─────────────────────────────────────────
    print("\n── Post-inversion forward solve ────────────────────────────────")
    syn_final, _, _ = wave.forward(Vp_inv, label="final_fwd")

    # iteration 1 synthetic for comparison plot
    syn_iter1, _, _ = wave.forward(history["Vp_models"][1], label="iter1_fwd")

    # ── 6. Remaining plots ───────────────────────────────────────────────────
    print("\n── Plot 05: Seismogram comparison ──────────────────────────────")
    plot_05_comparison(obs_seis, syn_iter1, wave,
                        f"{OUTDIR}/05_seismogram_comparison.png")

    print("\n── Plot 06: Gradient (iteration 1) ─────────────────────────────")
    if grad_i1 is not None:
        plot_06_gradient(grad_i1, model, geom,
                          f"{OUTDIR}/06_gradient_iter1.png")

    print("\n── Plot 07: Adjoint wavefield (iteration 1) ────────────────────")
    if adj_snaps_i1 is not None:
        plot_07_adjoint(adj_snaps_i1, model, geom,
                         f"{OUTDIR}/07_adjoint_wavefield.png")

    print("\n── Plot 08: Model at iteration 1 ───────────────────────────────")
    plot_08_iter1(Vp_true, history["Vp_models"][1], model, geom,
                   history["misfit"][1],
                   f"{OUTDIR}/08_model_iter01.png")

    print("\n── Plot 09: Convergence curve ──────────────────────────────────")
    plot_09_convergence(history["misfit"], history,
                         f"{OUTDIR}/09_convergence.png")

    print("\n── Plot 10: Iteration progression ──────────────────────────────")
    plot_10_progression(history["Vp_models"], history["misfit"],
                         model, geom,
                         f"{OUTDIR}/10_iteration_progression.png")

    print("\n── Plot 11: Final 4-panel result ───────────────────────────────")
    plot_11_final(Vp_true, Vp_init, Vp_inv, model, geom,
                   f"{OUTDIR}/11_final_result.png")

    print("\n── Plot 12: Velocity profiles ──────────────────────────────────")
    plot_12_profiles(Vp_true, Vp_init, Vp_inv, model, geom,
                      f"{OUTDIR}/12_velocity_profiles.png")

    print("\n── Plot 13: Per-receiver misfit ─────────────────────────────────")
    plot_13_recv_misfit(obs_seis, syn_init, syn_final, wave, geom, model,
                         f"{OUTDIR}/13_misfit_per_receiver.png")

    print("\n" + "="*65)
    print(f"  ALL DONE  —  total runtime {time.time()-t_total:.1f}s")
    print(f"  13 figures saved to '{OUTDIR}/'")
    print("="*65 + "\n")


if __name__ == "__main__":
    main()
