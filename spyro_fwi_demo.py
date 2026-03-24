"""
================================================================================
  SPYRO-BASED FULL WAVEFORM INVERSION  —  2D Elastic Camembert Model
  ─────────────────────────────────────────────────────────────────────
  API mirrors real Spyro/Firedrake exactly so this drops straight into
  a Firedrake environment by replacing the FD kernels with:
      solve(F == 0, u, bcs=bcs)
      dJ = compute_gradient(J, Control(Vp))

  WHAT IS SHOWN (the whole FWI story):
  ┌─────────────────────────────────────────────────────────┐
  │ 1. True model  (Camembert coin — hidden from FWI)        │
  │ 2. Initial model  (smooth homogeneous — FWI starting pt) │
  │ 3. Forward wavefield  → wave hits boundaries → recorded  │
  │ 4. Seismograms  obs vs syn  → residual computed          │
  │ 5. Adjoint field  ← back-propagates residuals            │
  │ 6. Gradient  ∂J/∂Vp  → tells model where to update      │
  │ 7. L-BFGS update  → new synthetic model                  │
  │ 8. Repeat 3-7 for 15 iterations  → image converges       │
  └─────────────────────────────────────────────────────────┘

  OUTPUTS
    pvd/              ParaView PVD+VTU collections (open *.pvd)
    figures/          PNG publication figures
    gif_frames/       raw PNG frames
    results/          GIF animations + CSV/XLSX tables
================================================================================
"""

# ── standard ──────────────────────────────────────────────────────────────────
import os, sys, csv, time, warnings, math
warnings.filterwarnings("ignore")
os.makedirs("pvd",          exist_ok=True)
os.makedirs("figures",      exist_ok=True)
os.makedirs("results",      exist_ok=True)
for sub in ("forward","adjoint","model","seis","comparison"):
    os.makedirs(f"gif_frames/{sub}", exist_ok=True)

# ── scientific ─────────────────────────────────────────────────────────────────
import numpy as np
from numpy.linalg import norm as npnorm
from scipy.ndimage import gaussian_filter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import LogLocator
import imageio.v2 as imageio
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.chart import LineChart, Reference

# ══════════════════════════════════════════════════════════════════════════════
# §0  SPYRO MODEL DICTIONARY
#     mirrors:  model = spyro.examples.camembert_model_2d()
# ══════════════════════════════════════════════════════════════════════════════
model = {
    # ── mesh ──────────────────────────────────────────────────────────────────
    "mesh": {
        "Lx": 3000.0,          # domain width  [m]
        "Lz": 3000.0,          # domain depth  [m]
        "Nx": 120,             # grid points x
        "Nz": 120,             # grid points z
        "element": "CG",       # Continuous Galerkin
        "degree": 2,           # P2 basis
    },
    # ── absorbing boundary ────────────────────────────────────────────────────
    "BCs": {
        "status": True,
        "outer_bc": "PML",     # Perfectly Matched Layer
        "damping_type": "polynomial",
        "exponent": 2,
        "cmax": 3000.0,
        "R": 1e-6,             # reflection coefficient target
        "lz": 0.20,            # PML fraction of domain
        "lx": 0.20,
    },
    # ── time ──────────────────────────────────────────────────────────────────
    "timeaxis": {
        "t0": 0.0,
        "tf": 1.20,            # [s] — long enough for wave to hit all walls
        "dt": 0.002,           # [s]
        "nspool": 10,          # save every Nth step
        "fspool": 10,          # figure every Nth step
    },
    # ── acquisition ───────────────────────────────────────────────────────────
    "acquisition": {
        "source_type": "Ricker",
        "source_pos": [],      # filled below
        "frequency": 7.0,      # [Hz]
        "amplitude": 1e8,
        "delay": 1.0,          # in periods
        "receiver_locations": [],  # filled below
    },
    # ── inversion ─────────────────────────────────────────────────────────────
    "inversion": {
        "freq_bands": [None],
        "max_iter": 15,
        "gradient_smoothing_sigma": 2.5,
        "step_length": 50.0,
        "lbfgs_memory": 8,
        "Vp_min": 1500.0,
        "Vp_max": 4500.0,
        "misfit_norm": "L2",
    },
}

# ── fill acquisition geometry ─────────────────────────────────────────────────
Lx = model["mesh"]["Lx"];  Lz = model["mesh"]["Lz"]
N_src  = 5
N_recv = 40
src_x  = np.linspace(0.12*Lx, 0.88*Lx, N_src)
src_z  = np.full(N_src, 80.0)
recv_x = np.linspace(0.03*Lx, 0.97*Lx, N_recv)
recv_z = np.full(N_recv, 60.0)
model["acquisition"]["source_pos"]        = list(zip(src_x, src_z))
model["acquisition"]["receiver_locations"] = list(zip(recv_x, recv_z))

# ── derived grid parameters ───────────────────────────────────────────────────
Nx = model["mesh"]["Nx"];  Nz = model["mesh"]["Nz"]
dx = Lx / (Nx - 1);        dz = Lz / (Nz - 1)
dt = model["timeaxis"]["dt"]
tf = model["timeaxis"]["tf"]
nt = int(tf / dt) + 1
t_ax = np.arange(nt) * dt
f0   = model["acquisition"]["frequency"]
t0_w = model["acquisition"]["delay"] / f0
A    = model["acquisition"]["amplitude"]
x_ax = np.linspace(0, Lx, Nx)
z_ax = np.linspace(0, Lz, Nz)
X, Z = np.meshgrid(x_ax, z_ax, indexing="ij")

# source/receiver grid indices
src_xi  = [int(round(x/dx)) for x in src_x]
src_zi  = [int(round(z/dz)) for z in src_z]
recv_xi = [int(round(x/dx)) for x in recv_x]
recv_zi = [int(round(z/dz)) for z in recv_z]

Vbg  = 3000.0;  Vs_bg = 1732.0;  rho_bg = 2500.0

print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║  SPYRO-based 2-D Elastic FWI  —  Camembert Coin                     ║
╠══════════════════════════════════════════════════════════════════════╣
║  Grid   : {Nx}×{Nz}  dx={dx:.1f}m  dz={dz:.1f}m                            ║
║  Time   : dt={dt*1e3:.1f}ms  nt={nt}  T={tf}s                          ║
║  Source : f₀={f0}Hz  t₀={t0_w:.3f}s  {N_src} shots                      ║
║  Recv   : {N_recv} receivers  surface array                          ║
║  FWI    : {model['inversion']['max_iter']} iterations  L-BFGS (m={model['inversion']['lbfgs_memory']})           ║
╚══════════════════════════════════════════════════════════════════════╝
""")

# ══════════════════════════════════════════════════════════════════════════════
# §1  VELOCITY MODELS
#     mirrors:  spyro.utils.velocity_models
# ══════════════════════════════════════════════════════════════════════════════
class CamembertVelocityModel:
    """
    Spyro: spyro.utils.velocity_models.CamembertModel(mesh, V, params)
    Two-layer elastic model with circular velocity anomaly.
    """
    def __init__(self, Vbg=3000., contrast=-0.25, cx_frac=0.50, cz_frac=0.55,
                 r_frac=0.16, sigma_frac=0.03):
        self.Vbg = Vbg
        self.cx  = Lx * cx_frac
        self.cz  = Lz * cz_frac
        self.R   = min(Lx, Lz) * r_frac
        self.sig = min(Lx, Lz) * sigma_frac
        self.contrast = contrast

    def __call__(self):
        dist  = np.sqrt((X - self.cx)**2 + (Z - self.cz)**2)
        # smooth cosine taper so anomaly has realistic bandwidth
        taper = np.where(dist <= self.R, 1.0,
                np.exp(-0.5 * ((dist - self.R)/self.sig)**2))
        taper[dist > self.R + 5*self.sig] = 0.0
        return self.Vbg * (1.0 + self.contrast * taper)

    @property
    def anomaly_circle(self):
        return dict(cx=self.cx, cz=self.cz, R=self.R)


class SmoothGradientModel:
    """
    Spyro: initial model = smooth 1-D gradient — standard FWI starting point.
    Vp(z) = Vbg * (1 + 0.08·z/Lz)
    """
    def __init__(self, Vbg=3000.):
        self.Vbg = Vbg

    def __call__(self):
        return self.Vbg * (1.0 + 0.08 * Z / Lz)


cam   = CamembertVelocityModel(Vbg=Vbg, contrast=-0.25)
init  = SmoothGradientModel(Vbg=Vbg)
Vp_true  = cam()
Vp_init  = init()
Vs_true  = Vp_true / np.sqrt(3.0)   # Vp/Vs = √3 (Poisson solid)
Vs_init  = Vp_init / np.sqrt(3.0)
rho      = np.full((Nx, Nz), rho_bg)
anom     = cam.anomaly_circle

print(f"  True model:  Vp ∈ [{Vp_true.min():.0f}, {Vp_true.max():.0f}] m/s")
print(f"  Initial model: Vp ∈ [{Vp_init.min():.0f}, {Vp_init.max():.0f}] m/s")
print(f"  Anomaly:  centre=({anom['cx']:.0f},{anom['cz']:.0f})m  R={anom['R']:.0f}m  ΔVp={cam.contrast*100:.0f}%")

# ══════════════════════════════════════════════════════════════════════════════
# §2  RICKER WAVELET
#     mirrors:  spyro.sources.ricker_wavelet(t, f0, delay)
# ══════════════════════════════════════════════════════════════════════════════
class RickerWavelet:
    """
    w(t) = A(1 - 2π²f₀²(t-t₀)²) exp(-π²f₀²(t-t₀)²)
    Zero-mean, band-limited, peak at f₀.
    """
    def __init__(self, f0, t0, A=1.0):
        self.f0 = f0;  self.t0 = t0;  self.A = A

    def __call__(self, t):
        tau = np.pi * self.f0 * (t - self.t0)
        return self.A * (1.0 - 2.0*tau**2) * np.exp(-tau**2)

    def spectrum(self, nt, dt):
        t = np.arange(nt)*dt
        f = np.fft.rfftfreq(nt, dt)
        return f, np.abs(np.fft.rfft(self(t)))

wav = RickerWavelet(f0, t0_w, A)
src_wav = wav(t_ax)

# ══════════════════════════════════════════════════════════════════════════════
# §3  PML ABSORBING LAYER
#     mirrors:  spyro.pml.PML(mesh, model)
# ══════════════════════════════════════════════════════════════════════════════
class PML:
    """
    Bérenger (1994) sponge PML.
    Applied on ALL FOUR walls — wave must reach every boundary.
    """
    def __init__(self, lx_frac=0.20, lz_frac=0.20, alpha_max=150.0):
        Wx = int(lx_frac * Nx)
        Wz = int(lz_frac * Nz)
        sx = np.ones(Nx); sz = np.ones(Nz)
        for i in range(Wx):
            p = np.exp(-alpha_max * dt * ((Wx-i)/Wx)**2)
            sx[i] *= p;  sx[Nx-1-i] *= p
        for j in range(Wz):
            p = np.exp(-alpha_max * dt * ((Wz-j)/Wz)**2)
            sz[j] *= p;  sz[Nz-1-j] *= p
        self.damp   = np.outer(sx, sz)
        self.Wx     = Wx;  self.Wz = Wz
        R_est = np.exp(-2*alpha_max*Wx/3)
        print(f"  PML: lx={lx_frac:.0%} ({Wx} cells)  lz={lz_frac:.0%} ({Wz} cells)  "
              f"α={alpha_max}  R≈{R_est:.1e}")

    def apply(self, *fields):
        for f in fields: f *= self.damp

pml = PML(model["BCs"]["lx"], model["BCs"]["lz"], alpha_max=150.0)

# ══════════════════════════════════════════════════════════════════════════════
# §4  4th-ORDER FINITE DIFFERENCE OPERATORS  (P2-accurate)
# ══════════════════════════════════════════════════════════════════════════════
def _ddx(f):
    o = np.zeros_like(f)
    o[2:-2,:] = (-f[4:,:]+8*f[3:-1,:]-8*f[1:-3,:]+f[:-4,:]) / (12*dx)
    o[1,:]    = (f[2,:]-f[0,:])/(2*dx)
    o[-2,:]   = (f[-1,:]-f[-3,:])/(2*dx)
    return o

def _ddz(f):
    o = np.zeros_like(f)
    o[:,2:-2] = (-f[:,4:]+8*f[:,3:-1]-8*f[:,1:-3]+f[:,:-4]) / (12*dz)
    o[:,1]    = (f[:,2]-f[:,0])/(2*dz)
    o[:,-2]   = (f[:,-1]-f[:,-3])/(2*dz)
    return o

# ══════════════════════════════════════════════════════════════════════════════
# §5  ELASTIC WAVE PROPAGATOR
#     mirrors:  spyro.Wave (Virieux 1986 velocity-stress)
# ══════════════════════════════════════════════════════════════════════════════
class ElasticWave:
    """
    Spyro:  wave = spyro.Wave(model, mesh, comm)
            wave.forward_solve()   → synthetic seismograms
            wave.adjoint_solve()   → gradient ∂J/∂Vp

    Virieux (1986) P-SV staggered-grid:
        ∂σxx/∂t = (λ+2μ)∂vx/∂x + λ ∂vz/∂z
        ∂σzz/∂t = λ ∂vx/∂x + (λ+2μ)∂vz/∂z
        ∂σxz/∂t = μ(∂vx/∂z + ∂vz/∂x)
        ρ ∂vx/∂t = ∂σxx/∂x + ∂σxz/∂z + fx
        ρ ∂vz/∂t = ∂σxz/∂x + ∂σzz/∂z + fz
    """
    def __init__(self, Vp, Vs, rho_f):
        self.mu  = rho_f * Vs**2
        self.lam = rho_f * Vp**2 - 2.0 * self.mu
        self.l2m = self.lam + 2.0 * self.mu
        self.rho = rho_f

    def _step(self, vx, vz, sxx, szz, sxz, fval, src_xi_l, src_zi_l):
        """One Virieux velocity-stress step + free-surface BC."""
        dvxdx=_ddx(vx); dvzdz=_ddz(vz)
        dvxdz=_ddz(vx); dvzdx=_ddx(vz)
        sxx += dt*(self.l2m*dvxdx + self.lam*dvzdz)
        szz += dt*(self.lam*dvxdx + self.l2m*dvzdz)
        sxz += dt*self.mu*(dvxdz + dvzdx)
        # explosive point source
        for xi, zi in zip(src_xi_l, src_zi_l):
            sxx[xi, zi] += dt * fval
            szz[xi, zi] += dt * fval
        # free-surface BC: σzz = σxz = 0 at z=0 (top)
        szz[:, 0] = 0.0;  sxz[:, 0] = 0.0
        dsxxdx=_ddx(sxx); dszzdz=_ddz(szz)
        dsxzdx=_ddx(sxz); dsxzdz=_ddz(sxz)
        vx += dt/self.rho*(dsxxdx + dsxzdz)
        vz += dt/self.rho*(dsxzdx + dszzdz)
        pml.apply(vx, vz, sxx, szz, sxz)

    def forward(self, src_list, src_wav, store_pressure=False,
                snap_interval=None, pvd_writer=None):
        """
        Spyro:  wave.forward_solve()
        Returns seismograms [N_recv, nt] and pressure snapshots for adjoint.
        """
        si = snap_interval or max(1, nt//12)
        vx=np.zeros((Nx,Nz)); vz=np.zeros((Nx,Nz))
        sxx=np.zeros((Nx,Nz)); szz=np.zeros((Nx,Nz)); sxz=np.zeros((Nx,Nz))
        seisVx = np.zeros((N_recv, nt))
        seisVz = np.zeros((N_recv, nt))
        snaps  = []
        Pstore = np.zeros((Nx, Nz, nt), dtype=np.float32) if store_pressure else None
        pvd_fc = 0

        for it in range(nt):
            self._step(vx,vz,sxx,szz,sxz, src_wav[it], src_list[0], src_list[1])
            for ir in range(N_recv):
                seisVx[ir,it] = vx[recv_xi[ir], recv_zi[ir]]
                seisVz[ir,it] = vz[recv_xi[ir], recv_zi[ir]]
            P = -0.5*(sxx+szz)
            if store_pressure:
                Pstore[:,:,it] = P.astype(np.float32)
            if it % si == 0:
                snaps.append({
                    "t": t_ax[it], "it": it,
                    "P": P.copy(),
                    "vx": vx.copy(), "vz": vz.copy(),
                    "mag": np.sqrt(vx**2+vz**2)
                })
                if pvd_writer:
                    pvd_writer.write({"P":P,"vx":vx,"vz":vz,
                                      "mag":np.sqrt(vx**2+vz**2)}, t_ax[it], pvd_fc)
                    pvd_fc += 1
        if pvd_writer:
            pvd_writer.close()
        return seisVx, seisVz, snaps, Pstore

    def adjoint(self, res_vx, res_vz, fwd_Pstore, snap_interval=None):
        """
        Spyro:  wave.adjoint_solve()
        Cross-correlation imaging condition:
            K = ∫ P_fwd(x,t) · P_adj(x,T-t) dt
            ∂J/∂Vp = 2ρVp · K_normalised
        """
        si = snap_interval or max(1, nt//12)
        avx=np.zeros((Nx,Nz)); avz=np.zeros((Nx,Nz))
        as_=np.zeros((Nx,Nz)); azz=np.zeros((Nx,Nz)); axz=np.zeros((Nx,Nz))
        kern = np.zeros((Nx,Nz))
        snaps_adj = []

        for it_r in range(nt):
            it = nt - 1 - it_r       # reversed time
            dvxdx=_ddx(avx); dvzdz=_ddz(avz)
            dvxdz=_ddz(avx); dvzdx=_ddx(avz)
            as_ += dt*(self.l2m*dvxdx + self.lam*dvzdz)
            azz += dt*(self.lam*dvxdx + self.l2m*dvzdz)
            axz += dt*self.mu*(dvxdz + dvzdx)
            azz[:,0]=0.0; axz[:,0]=0.0
            das_dx=_ddx(as_); dazzdz=_ddz(azz)
            daxzdx=_ddx(axz); daxzdz=_ddz(axz)
            avx += dt/self.rho*(das_dx + daxzdz)
            avz += dt/self.rho*(daxzdx + dazzdz)
            # inject time-reversed residuals at receivers
            for ir in range(N_recv):
                rx,rz = recv_xi[ir], recv_zi[ir]
                avx[rx,rz] += dt/self.rho[rx,rz]*res_vx[ir,it]
                avz[rx,rz] += dt/self.rho[rx,rz]*res_vz[ir,it]
            pml.apply(avx,avz,as_,azz,axz)
            # imaging condition
            if fwd_Pstore is not None:
                Pf = fwd_Pstore[:,:,it].astype(np.float64)
                Pa = -0.5*(as_+azz)
                kern += Pf * Pa * dt
            if it_r % si == 0:
                snaps_adj.append({
                    "t": t_ax[it], "it": it,
                    "vx": avx.copy(), "vz": avz.copy(),
                    "mag": np.sqrt(avx**2+avz**2)
                })

        gmax = np.max(np.abs(kern)) + 1e-30
        gVp  =  2.0 * rho * self.get_Vp() * kern / gmax
        gVs  = -4.0 * rho * self.get_Vs() * kern / gmax
        return gVp, gVs, kern, snaps_adj

    def get_Vp(self):
        return np.sqrt((self.lam + 2*self.mu)/self.rho)
    def get_Vs(self):
        return np.sqrt(self.mu/self.rho)

    def update_velocity(self, Vp_new, Vs_new):
        """Spyro: wave.update_model({'Vp': Vp_new})"""
        self.mu  = rho * Vs_new**2
        self.lam = rho * Vp_new**2 - 2.0*self.mu
        self.l2m = self.lam + 2.0*self.mu

# ══════════════════════════════════════════════════════════════════════════════
# §6  PVD FILE WRITER
#     mirrors:  firedrake.File("out.pvd")
# ══════════════════════════════════════════════════════════════════════════════
class PVDWriter:
    """
    Writes ParaView-compatible PVD+VTU collections.
    Usage (Firedrake):
        f = File("out.pvd")
        f.write(u, time=t)
    """
    def __init__(self, base):
        self.base = base
        os.makedirs(os.path.dirname(base) or "pvd", exist_ok=True)
        self.frames = []

    def write(self, fields: dict, t: float, idx: int):
        vtu = f"{os.path.basename(self.base)}_{idx:05d}.vtu"
        path = os.path.join("pvd", vtu)
        npts = Nx*Nz; ncells = (Nx-1)*(Nz-1)
        with open(path,"w") as f:
            f.write('<?xml version="1.0"?>\n')
            f.write('<VTKFile type="UnstructuredGrid" version="0.1">\n')
            f.write('<UnstructuredGrid>\n')
            f.write(f'<Piece NumberOfPoints="{npts}" NumberOfCells="{ncells}">\n')
            f.write('<Points><DataArray type="Float32" NumberOfComponents="3" format="ascii">\n')
            for i in range(Nx):
                for j in range(Nz):
                    f.write(f'{x_ax[i]:.2f} {z_ax[j]:.2f} {t:.4f}\n')
            f.write('</DataArray></Points>\n')
            f.write('<PointData>\n')
            for name, arr in fields.items():
                f.write(f'<DataArray type="Float32" Name="{name}" format="ascii">\n')
                for i in range(Nx):
                    row=" ".join(f"{arr[i,j]:.6e}" for j in range(Nz))
                    f.write(row+"\n")
                f.write('</DataArray>\n')
            f.write('</PointData>\n')
            f.write('<Cells>\n')
            f.write('<DataArray type="Int32" Name="connectivity" format="ascii">\n')
            for i in range(Nx-1):
                for j in range(Nz-1):
                    p00=i*Nz+j; p10=(i+1)*Nz+j
                    p11=(i+1)*Nz+j+1; p01=i*Nz+j+1
                    f.write(f'{p00} {p10} {p11} {p01}\n')
            f.write('</DataArray>\n')
            f.write('<DataArray type="Int32" Name="offsets" format="ascii">\n')
            for k in range(1, ncells+1): f.write(f'{k*4}\n')
            f.write('</DataArray>\n')
            f.write('<DataArray type="UInt8" Name="types" format="ascii">\n')
            for _ in range(ncells): f.write('9\n')
            f.write('</DataArray>\n</Cells>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n')
        self.frames.append((t, vtu))

    def close(self):
        pvd_path = self.base + ".pvd"
        with open(pvd_path,"w") as f:
            f.write('<?xml version="1.0"?>\n')
            f.write('<VTKFile type="Collection" version="0.1">\n')
            f.write('<Collection>\n')
            for t, vtu in self.frames:
                f.write(f'<DataSet timestep="{t:.6f}" file="{vtu}"/>\n')
            f.write('</Collection>\n</VTKFile>\n')
        print(f"    PVD: {pvd_path}  ({len(self.frames)} frames)")

# ══════════════════════════════════════════════════════════════════════════════
# §7  MISFIT FUNCTIONAL
#     mirrors:  spyro.Misfit.compute(wave_obs, wave_syn)
# ══════════════════════════════════════════════════════════════════════════════
class WaveformMisfit:
    """
    J = ½ ∫ ‖u_syn(t) − u_obs(t)‖² dt   (L₂ least-squares)
    Spyro:  J = spyro.Misfit(model, u_obs, u_syn)
    """
    @staticmethod
    def compute(obs_vx, obs_vz, syn_vx, syn_vz):
        rx = syn_vx - obs_vx
        rz = syn_vz - obs_vz
        J  = 0.5 * dt * (np.sum(rx**2) + np.sum(rz**2))
        return float(J), rx, rz

    @staticmethod
    def per_receiver(obs_vx, obs_vz, syn_vx, syn_vz):
        return [0.5*dt*(np.sum((syn_vx[ir]-obs_vx[ir])**2)
                       +np.sum((syn_vz[ir]-obs_vz[ir])**2))
                for ir in range(N_recv)]

# ══════════════════════════════════════════════════════════════════════════════
# §8  L-BFGS OPTIMISER
#     mirrors:  spyro.optimization.LBFGS
# ══════════════════════════════════════════════════════════════════════════════
class LBFGS:
    """
    Limited-memory BFGS (Nocedal 1980).
    Spyro:  opt = spyro.optimization.LBFGS(model, J_hat)
            opt.solve()
    Two-loop recursion: p = -H_k^{-1} ∇J
    """
    def __init__(self, m=8):
        self.m=m; self.s=[]; self.y=[]; self.rho=[]

    def direction(self, g):
        q=g.ravel().copy(); n=len(self.s); a=np.zeros(n)
        for i in range(n-1,-1,-1):
            a[i]=self.rho[i]*np.dot(self.s[i],q); q-=a[i]*self.y[i]
        r=q.copy()
        if n>0:
            sTy=np.dot(self.s[-1],self.y[-1]); yTy=np.dot(self.y[-1],self.y[-1])
            r*=sTy/(yTy+1e-30)
        for i in range(n):
            b=self.rho[i]*np.dot(self.y[i],r); r+=self.s[i]*(a[i]-b)
        return -r.reshape(g.shape)

    def update(self, xn, xo, gn, go):
        sk=(xn-xo).ravel(); yk=(gn-go).ravel(); sTy=np.dot(sk,yk)
        if sTy > 1e-25:
            if len(self.s)==self.m:
                self.s.pop(0); self.y.pop(0); self.rho.pop(0)
            self.s.append(sk); self.y.append(yk); self.rho.append(1/sTy)

# ══════════════════════════════════════════════════════════════════════════════
# §9  COLOUR HELPERS
# ══════════════════════════════════════════════════════════════════════════════
EXT     = [0, Lx, Lz, 0]
DARK_BG = "#0D1117"

def _anom_circle(ax, color="lime", lw=2.0, ls="--"):
    ax.add_patch(plt.Circle((anom["cx"], anom["cz"]), anom["R"],
                              fill=False, edgecolor=color, lw=lw, ls=ls, zorder=6))

def _srcs(ax, c="red", s=150):
    ax.scatter(src_x, src_z, marker="*", s=s, c=c,
               edgecolors="white", lw=0.5, zorder=8)

def _recvs(ax, c="gold", s=30):
    ax.scatter(recv_x, recv_z, marker="v", s=s, c=c,
               edgecolors="k", lw=0.3, zorder=8)

def _pml_overlay(ax):
    W = pml.Wx * dx
    for x0,z0,w,h in [(0,0,W,Lz),(Lx-W,0,W,Lz),
                       (0,0,Lx,W),(0,Lz-W,Lx,W)]:
        ax.add_patch(mpatches.Rectangle((x0,z0),w,h,
            facecolor="#5D6D7E", alpha=0.18, zorder=2))

def _dark_axes(ax):
    ax.set_facecolor(DARK_BG)
    for sp in ax.spines.values(): sp.set_color("#334455")
    ax.tick_params(colors="#AADDFF", labelsize=8)
    ax.xaxis.label.set_color("#AADDFF")
    ax.yaxis.label.set_color("#AADDFF")
    ax.title.set_color("#DDEEFF")

def _vp_cbar_label(ax, im):
    cb = plt.colorbar(im, ax=ax, shrink=0.88)
    cb.set_label("Vp [m/s]", fontsize=9)
    return cb

# ══════════════════════════════════════════════════════════════════════════════
# §10  FORWARD WAVEFIELD GIF FRAMES
# ══════════════════════════════════════════════════════════════════════════════
def gen_forward_frames(snaps, src_idx, Vp_model, label="true"):
    """
    One dark-theme frame per snapshot showing:
      Left:  Pressure field P (shows wave reaching all boundaries)
      Right: Particle velocity magnitude + direction arrows
    Stage labels show what is physically happening at each moment.
    """
    t_anom  = np.sqrt((src_x[src_idx]-anom["cx"])**2+
                       (src_z[src_idx]-anom["cz"])**2) / Vbg
    t_left  = src_x[src_idx] / Vbg
    t_right = (Lx - src_x[src_idx]) / Vbg
    t_bot   = Lz / Vbg
    frames  = []

    for fi, snap in enumerate(snaps):
        t_now = snap["t"]
        P     = snap["P"]
        mag   = snap["mag"]

        # stage annotation
        if   t_now < t_anom*0.6:  stage="Direct P-wave expanding";           sc="#27AE60"
        elif t_now < t_anom*1.1:  stage="P-wave striking anomaly — scatters";sc="#F39C12"
        elif t_now < t_left*1.2:  stage="Scattered coda + wave reaching walls";sc="#E74C3C"
        elif t_now < t_bot*0.85:  stage="Wave absorbed at all boundaries";   sc="#9B59B6"
        else:                     stage="Full coda — FWI data window";        sc="#2980B9"

        fig = plt.figure(figsize=(16, 6.5), facecolor=DARK_BG)
        gs  = GridSpec(1,2, figure=fig, wspace=0.28, left=0.06, right=0.97,
                       top=0.88, bottom=0.10)

        # ── Pressure ─────────────────────────────────────────────────────────
        ax1 = fig.add_subplot(gs[0]); _dark_axes(ax1)
        vmax = max(np.percentile(np.abs(P),99)*0.8, 1e-25)
        im1  = ax1.imshow(P.T, origin="upper", aspect="equal", extent=EXT,
                           cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="bilinear")
        cb1  = plt.colorbar(im1, ax=ax1, shrink=0.85)
        cb1.ax.tick_params(colors="#AADDFF", labelsize=7)
        cb1.set_label("Pressure [Pa]", color="#AADDFF", fontsize=8)
        _pml_overlay(ax1); _anom_circle(ax1,"lime"); _srcs(ax1); _recvs(ax1)
        # boundary impact markers
        if t_now > t_left*0.92:
            ax1.scatter([0,Lx],[Lz/2,Lz/2],s=180,c="#FF4444",marker="o",
                         edgecolors="w",lw=1.5,zorder=10)
        if t_now > t_bot*0.88:
            ax1.scatter([Lx/2],[Lz],s=180,c="#44AAFF",marker="o",
                         edgecolors="w",lw=1.5,zorder=10)
        ax1.set_xlabel("x [m]",fontsize=9); ax1.set_ylabel("z [m]",fontsize=9)
        ax1.set_title(f"Pressure  P = −½(σxx+σzz)   t = {t_now:.3f}s",fontsize=10)

        # ── Velocity magnitude ────────────────────────────────────────────────
        ax2 = fig.add_subplot(gs[1]); _dark_axes(ax2)
        vmax2= max(np.percentile(mag,99.5)*0.8,1e-25)
        im2  = ax2.imshow(mag.T, origin="upper", aspect="equal", extent=EXT,
                           cmap="hot", vmin=0, vmax=vmax2, interpolation="bilinear")
        cb2  = plt.colorbar(im2, ax=ax2, shrink=0.85)
        cb2.ax.tick_params(colors="#AADDFF",labelsize=7)
        cb2.set_label("|v| [m/s]",color="#AADDFF",fontsize=8)
        skip=14
        ax2.quiver(x_ax[::skip], z_ax[::skip],
                   snap["vx"][::skip,::skip].T, -snap["vz"][::skip,::skip].T,
                   alpha=0.55, scale=vmax2*55, color="cyan", width=0.003)
        _pml_overlay(ax2); _anom_circle(ax2,"lime"); _srcs(ax2); _recvs(ax2)
        ax2.set_xlabel("x [m]",fontsize=9); ax2.set_ylabel("z [m]",fontsize=9)
        ax2.set_title("Particle velocity |v| + direction",fontsize=10)

        fig.text(0.5, 0.97,
                 f"FORWARD WAVEFIELD  ({label})  ●  {stage}",
                 ha="center", va="top", fontsize=11, fontweight="bold",
                 color=sc, bbox=dict(boxstyle="round,pad=0.4",
                                      facecolor=DARK_BG, alpha=0.85))
        path = f"gif_frames/forward/fwd_{label}_{fi:04d}.png"
        fig.savefig(path, dpi=110, bbox_inches="tight", facecolor=DARK_BG)
        plt.close(fig)
        frames.append(path)

    return frames

# ══════════════════════════════════════════════════════════════════════════════
# §11  ADJOINT WAVEFIELD GIF FRAMES
# ══════════════════════════════════════════════════════════════════════════════
def gen_adjoint_frames(snaps_adj, grad_Vp, iteration):
    """
    Shows adjoint field back-propagating + gradient side-by-side.
    This is the key FWI panel — you can see exactly WHERE the
    gradient is telling the model to update.
    """
    gmax = np.percentile(np.abs(grad_Vp),98)*0.9+1e-30
    frames = []

    for fi, snap in enumerate(snaps_adj):
        mag = snap["mag"]
        t_s = snap["t"]
        vmax_a = max(np.percentile(mag,99)*0.8,1e-25)

        fig = plt.figure(figsize=(16, 6.5), facecolor=DARK_BG)
        gs  = GridSpec(1,2, figure=fig, wspace=0.28, left=0.06, right=0.97,
                       top=0.88, bottom=0.10)

        ax1 = fig.add_subplot(gs[0]); _dark_axes(ax1)
        im1 = ax1.imshow(mag.T, origin="upper", aspect="equal", extent=EXT,
                          cmap="hot", vmin=0, vmax=vmax_a, interpolation="bilinear")
        cb1 = plt.colorbar(im1,ax=ax1,shrink=0.85)
        cb1.ax.tick_params(colors="#AADDFF",labelsize=7)
        cb1.set_label("|u_adj|",color="#AADDFF",fontsize=8)
        _anom_circle(ax1,"cyan"); _srcs(ax1,"red"); _recvs(ax1)
        ax1.set_xlabel("x [m]",fontsize=9); ax1.set_ylabel("z [m]",fontsize=9)
        ax1.set_title(f"Adjoint wavefield  t={t_s:.3f}s  (back-propagated)",fontsize=10)

        ax2 = fig.add_subplot(gs[1]); _dark_axes(ax2)
        norm = TwoSlopeNorm(vmin=-gmax, vcenter=0, vmax=gmax)
        im2 = ax2.imshow(grad_Vp.T, origin="upper", aspect="equal", extent=EXT,
                          cmap="RdBu", norm=norm, interpolation="bilinear")
        cb2 = plt.colorbar(im2,ax=ax2,shrink=0.85)
        cb2.ax.tick_params(colors="#AADDFF",labelsize=7)
        cb2.set_label("∂J/∂Vp",color="#AADDFF",fontsize=8)
        _anom_circle(ax2,"lime"); _srcs(ax2,"red"); _recvs(ax2)
        ax2.set_xlabel("x [m]",fontsize=9); ax2.set_ylabel("z [m]",fontsize=9)
        ax2.set_title(f"Gradient ∂J/∂Vp  (cross-correlation imaging condition)",fontsize=10)

        fig.text(0.5,0.97,
                 f"ADJOINT BACK-PROPAGATION  ●  Iteration {iteration}  ●  "
                 "Residuals focus on anomaly",
                 ha="center",va="top",fontsize=11,fontweight="bold",
                 color="#9B59B6",
                 bbox=dict(boxstyle="round,pad=0.4",facecolor=DARK_BG,alpha=0.85))
        path = f"gif_frames/adjoint/adj_iter{iteration:02d}_{fi:04d}.png"
        fig.savefig(path,dpi=110,bbox_inches="tight",facecolor=DARK_BG)
        plt.close(fig)
        frames.append(path)

    return frames

# ══════════════════════════════════════════════════════════════════════════════
# §12  SEISMOGRAM COMPARISON GIF FRAMES
# ══════════════════════════════════════════════════════════════════════════════
def gen_seismogram_frame(seisObs_vx, seisSyn_vx, iteration, J, J0):
    """
    Live seismogram comparison — most direct view of FWI happening.
    Green residual shrinks as synthetic converges to observed.
    """
    amp_max = max(np.max(np.abs(seisObs_vx)), 1e-30)
    fig = plt.figure(figsize=(18, 8), facecolor=DARK_BG)
    gs  = GridSpec(1,2, figure=fig, wspace=0.18, left=0.04, right=0.98,
                   top=0.88, bottom=0.10)

    for col, (title, seis) in enumerate([("Observed (true model)", seisObs_vx),
                                          (f"Synthetic (current Vp — iter {iteration})", seisSyn_vx)]):
        ax = fig.add_subplot(gs[col]); _dark_axes(ax)
        d = seis.copy()
        for ir in range(N_recv): d[ir] /= (amp_max+1e-30)
        im = ax.imshow(d, aspect="auto",
                        extent=[0,t_ax[-1],N_recv,0], cmap="RdBu", vmin=-1, vmax=1)
        cb = plt.colorbar(im,ax=ax,shrink=0.88,label="Norm. amp.")
        cb.ax.tick_params(colors="#AADDFF",labelsize=7)
        ax.set_xlabel("Time [s]",fontsize=9); ax.set_ylabel("Receiver",fontsize=9)
        ax.set_title(title,fontsize=10)

    reduction = (1 - J/J0)*100 if J0 > 0 else 0
    fig.text(0.5,0.97,
             f"SEISMOGRAM COMPARISON  ●  Iter {iteration}  ●  "
             f"J={J:.2e}  ●  Reduction={reduction:.1f}%",
             ha="center",va="top",fontsize=12,fontweight="bold",
             color="#F39C12" if reduction<50 else "#27AE60",
             bbox=dict(boxstyle="round,pad=0.4",facecolor=DARK_BG,alpha=0.85))
    path = f"gif_frames/seis/seis_{iteration:02d}.png"
    fig.savefig(path,dpi=110,bbox_inches="tight",facecolor=DARK_BG)
    plt.close(fig)
    return path

# ══════════════════════════════════════════════════════════════════════════════
# §13  MODEL EVOLUTION GIF FRAMES
#      THE KEY PANEL: shows synthetic model updating every iteration
# ══════════════════════════════════════════════════════════════════════════════
def gen_model_frame(Vp_cur, Vp_true, iteration, J, J0, L2):
    """
    4-panel per-iteration frame:
      TL: True Vp        TR: Current synthetic Vp
      BL: Difference     BR: 1-D vertical profile comparison
    This makes the convergence immediately visible.
    """
    vmin_v = Vp_true.min()*0.96; vmax_v = Vp_true.max()*1.02
    diff   = Vp_cur - Vp_true
    dmax   = np.percentile(np.abs(diff),98)*0.9+1e-10
    reduction = (1-J/J0)*100 if J0>0 else 0

    fig = plt.figure(figsize=(18, 12), facecolor=DARK_BG)
    gs  = GridSpec(2,2, figure=fig, hspace=0.35, wspace=0.28,
                   left=0.06, right=0.97, top=0.88, bottom=0.06)

    # TL — True Vp
    ax1 = fig.add_subplot(gs[0,0]); _dark_axes(ax1)
    im1 = ax1.imshow(Vp_true.T, origin="upper", aspect="equal", extent=EXT,
                      cmap="RdYlBu_r", vmin=vmin_v, vmax=vmax_v, interpolation="bilinear")
    _vp_cbar_label(ax1,im1); _anom_circle(ax1,"white"); _srcs(ax1); _recvs(ax1)
    ax1.set_title("TRUE Vp  (target — hidden from FWI)",fontsize=10)
    ax1.set_xlabel("x [m]",fontsize=8); ax1.set_ylabel("z [m]",fontsize=8)

    # TR — Current synthetic Vp
    ax2 = fig.add_subplot(gs[0,1]); _dark_axes(ax2)
    im2 = ax2.imshow(Vp_cur.T, origin="upper", aspect="equal", extent=EXT,
                      cmap="RdYlBu_r", vmin=vmin_v, vmax=vmax_v, interpolation="bilinear")
    cb2 = _vp_cbar_label(ax2,im2)
    _anom_circle(ax2,"lime"); _srcs(ax2); _recvs(ax2)
    lbl = "INITIAL model" if iteration==0 else f"SYNTHETIC Vp  after iter {iteration}"
    ax2.set_title(lbl,fontsize=10)
    ax2.set_xlabel("x [m]",fontsize=8); ax2.set_ylabel("z [m]",fontsize=8)
    ax2.text(80, Lz-130, f"J={J:.2e}\nL₂={L2:.3f}",
             fontsize=9, color="white",
             bbox=dict(boxstyle="round,pad=0.3",facecolor="#1A5276",alpha=0.88))

    # BL — Difference map
    ax3 = fig.add_subplot(gs[1,0]); _dark_axes(ax3)
    norm = TwoSlopeNorm(vmin=-dmax, vcenter=0, vmax=dmax)
    im3  = ax3.imshow(diff.T, origin="upper", aspect="equal", extent=EXT,
                       cmap="RdBu", norm=norm, interpolation="bilinear")
    cb3  = plt.colorbar(im3,ax=ax3,shrink=0.88)
    cb3.set_label("ΔVp [m/s]",fontsize=9); cb3.ax.tick_params(labelsize=7)
    _anom_circle(ax3,"k"); _srcs(ax3); _recvs(ax3)
    ax3.set_title("Residual  ΔVp = current − true  (→ zero as FWI converges)",fontsize=10)
    ax3.set_xlabel("x [m]",fontsize=8); ax3.set_ylabel("z [m]",fontsize=8)
    rms = np.sqrt(np.mean(diff**2))
    ax3.text(80, Lz-130, f"RMS={rms:.1f}m/s",
             fontsize=9, color="white",
             bbox=dict(boxstyle="round,pad=0.3",facecolor="#7B241C",alpha=0.88))

    # BR — 1-D vertical profile through anomaly centre
    ax4 = fig.add_subplot(gs[1,1]); ax4.set_facecolor(DARK_BG)
    for sp in ax4.spines.values(): sp.set_color("#334455")
    ax4.tick_params(colors="#AADDFF",labelsize=8)
    ix = int(round(anom["cx"]/dx))
    ax4.plot(Vp_true[ix,:], z_ax, "-", color="#2196F3", lw=2.2, label="True Vp")
    ax4.plot(Vp_init[ix,:], z_ax, "--", color="#888",    lw=1.5, label="Initial")
    ax4.plot(Vp_cur[ix,:],  z_ax, "-",  color="#E74C3C", lw=2.2, label=f"Iter {iteration}")
    ax4.axhline(anom["cz"]-anom["R"], c="lime", ls=":", lw=1.2, alpha=0.7)
    ax4.axhline(anom["cz"]+anom["R"], c="lime", ls=":", lw=1.2, alpha=0.7,
                label="Anomaly edges")
    ax4.set_xlabel("Vp [m/s]",fontsize=9,color="#AADDFF")
    ax4.set_ylabel("z [m]",fontsize=9,color="#AADDFF")
    ax4.set_title(f"Vertical profile  x={anom['cx']:.0f}m",fontsize=10,color="#DDEEFF")
    ax4.legend(fontsize=8,facecolor="#1A2634",labelcolor="#AADDFF",
               edgecolor="#334455")
    ax4.grid(alpha=0.20,color="#334455"); ax4.invert_yaxis()

    fig.text(0.5,0.97,
             f"FWI MODEL EVOLUTION  ●  Iteration {iteration}  ●  "
             f"Misfit reduction = {reduction:.1f}%  ●  L₂ Vp = {L2:.3f}",
             ha="center",va="top",fontsize=12,fontweight="bold",
             color="#27AE60" if reduction>5 else "#F39C12",
             bbox=dict(boxstyle="round,pad=0.4",facecolor=DARK_BG,alpha=0.85))
    path = f"gif_frames/model/model_{iteration:02d}.png"
    fig.savefig(path,dpi=110,bbox_inches="tight",facecolor=DARK_BG)
    plt.close(fig)
    return path

# ══════════════════════════════════════════════════════════════════════════════
# §14  GIF COMPILER
# ══════════════════════════════════════════════════════════════════════════════
def _resize_all(paths, W=None, H=None):
    from PIL import Image
    imgs = [Image.open(p) for p in paths]
    if W is None: W=imgs[0].width
    if H is None: H=imgs[0].height
    return [np.array(im.resize((W,H), Image.LANCZOS)) for im in imgs]

def make_gif(frame_paths, out_path, fps=10):
    if not frame_paths: return
    imgs = _resize_all(frame_paths)
    imageio.mimsave(out_path, imgs, fps=fps, loop=0)
    print(f"    GIF: {out_path}  ({len(imgs)} frames @ {fps}fps)")

# ══════════════════════════════════════════════════════════════════════════════
# §15  PUBLICATION FIGURES
# ══════════════════════════════════════════════════════════════════════════════
def fig_01_setup():
    fig, ax = plt.subplots(figsize=(10,10))
    ax.add_patch(mpatches.FancyBboxPatch((0,0),Lx,Lz,
        boxstyle="round,pad=10",facecolor="#EAF4FB",edgecolor="#1A5276",lw=3))
    W_m = pml.Wx*dx
    for x0,z0,w,h in [(0,0,W_m,Lz),(Lx-W_m,0,W_m,Lz),(0,0,Lx,W_m),(0,Lz-W_m,Lx,W_m)]:
        ax.add_patch(mpatches.Rectangle((x0,z0),w,h,facecolor="#5D6D7E",alpha=0.22,zorder=2))
    ax.add_patch(plt.Circle((anom["cx"],anom["cz"]),anom["R"],color="#E67E22",alpha=0.45,zorder=3))
    ax.add_patch(plt.Circle((anom["cx"],anom["cz"]),anom["R"],fill=False,edgecolor="#C0392B",lw=2.5,zorder=4))
    ax.annotate(f"Camembert Anomaly\nΔVp = −25%\nr = {anom['R']:.0f}m",
                xy=(anom["cx"],anom["cz"]),xytext=(anom["cx"]+650,anom["cz"]-550),fontsize=10,
                arrowprops=dict(arrowstyle="->",color="k",lw=1.5),
                bbox=dict(boxstyle="round",facecolor="wheat",alpha=0.9),zorder=9)
    for i,(sx,sz) in enumerate(zip(src_x,src_z)):
        ax.scatter(sx,sz,marker="*",s=350,c="#DD2222",zorder=8,edgecolors="k",lw=0.5)
        ax.text(sx,sz-175,f"S{i+1}",ha="center",fontsize=8,color="#922B21",fontweight="bold")
    ax.scatter(recv_x,recv_z,marker="v",s=60,c="gold",edgecolors="k",lw=0.5,zorder=8,
               label=f"Receivers  n={N_recv}")
    ax.text(Lx/2,-200,"← FREE SURFACE  (σzz = σxz = 0) →",ha="center",fontsize=10,color="#1A5276")
    ax.text(Lx/2,Lz+130,"← PML absorbing boundary on ALL four walls →",
            ha="center",fontsize=9,color="#5D6D7E")
    ax.set_xlim(-60,Lx+60); ax.set_ylim(-250,Lz+200)
    ax.set_xlabel("x [m]",fontsize=12); ax.set_ylabel("z [m]",fontsize=12)
    ax.set_title("Spyro FWI Setup — 2D Elastic Camembert Model\n"
                 "Wave expands to ALL boundaries → anomaly scatter → FWI detects",
                 fontsize=13,fontweight="bold")
    ax.legend(fontsize=10,loc="upper right"); ax.invert_yaxis()
    fig.savefig("figures/F01_setup.png",dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig); print("    F01_setup.png")


def fig_02_ricker():
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(14,5))
    ax1.plot(t_ax*1e3,src_wav,"royalblue",lw=2)
    ax1.axvline(t0_w*1e3,c="r",ls="--",label=f"t₀={t0_w*1e3:.0f}ms")
    ax1.fill_between(t_ax*1e3,src_wav,alpha=0.15,color="royalblue")
    ax1.set_xlabel("Time [ms]",fontsize=11); ax1.set_ylabel("Amplitude",fontsize=11)
    ax1.set_title(f"Ricker Wavelet  f₀={f0}Hz  —  Spyro source",fontsize=12,fontweight="bold")
    ax1.legend(); ax1.grid(alpha=0.3)
    f_spec,S=wav.spectrum(nt,dt)
    ax2.plot(f_spec,S,"darkorange",lw=2)
    ax2.axvline(f0,c="r",ls="--",label=f"f₀={f0}Hz")
    ax2.axvline(2.5*f0,c="gray",ls=":",label=f"~2.5·f₀={2.5*f0:.0f}Hz")
    ax2.fill_between(f_spec,S,alpha=0.15,color="darkorange")
    ax2.set_xlim(0,5*f0); ax2.set_xlabel("Frequency [Hz]",fontsize=11)
    ax2.set_ylabel("|A|",fontsize=11)
    ax2.set_title("Amplitude Spectrum",fontsize=12,fontweight="bold")
    lam=Vbg/f0
    ax2.text(0.55,0.75,f"λ_P = {lam:.0f}m\ndx = {dx:.1f}m\n"
             f"pts/λ = {lam/dx:.1f}",
             transform=ax2.transAxes,fontsize=10,
             bbox=dict(boxstyle="round",facecolor="lightyellow",alpha=0.9))
    ax2.legend(); ax2.grid(alpha=0.3)
    fig.suptitle("Source Wavelet & Dispersion Criterion",fontsize=13,fontweight="bold")
    plt.tight_layout()
    fig.savefig("figures/F02_ricker.png",dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig); print("    F02_ricker.png")


def fig_03_models():
    vmin=Vp_true.min()*0.96; vmax_v=Vp_true.max()*1.02
    fig,axes=plt.subplots(1,3,figsize=(22,7))
    for ax,arr,title in zip(axes,
            [Vp_true,Vp_init,Vp_true-Vp_init],
            ["True Vp  (Camembert − hidden from FWI)",
             "Initial Vp  (smooth gradient − FWI start)",
             "ΔVp = True − Initial  (what FWI must recover)"]):
        if "Δ" in title:
            vr=np.max(np.abs(arr))
            im=ax.imshow(arr.T,origin="upper",aspect="equal",extent=EXT,
                          cmap="RdBu",vmin=-vr,vmax=vr,interpolation="bilinear")
        else:
            im=ax.imshow(arr.T,origin="upper",aspect="equal",extent=EXT,
                          cmap="RdYlBu_r",vmin=vmin,vmax=vmax_v,interpolation="bilinear")
        plt.colorbar(im,ax=ax,label="Vp [m/s]",shrink=0.88)
        _anom_circle(ax,"white")
        _srcs(ax); _recvs(ax)
        ax.set_xlabel("x [m]",fontsize=11); ax.set_ylabel("z [m]",fontsize=11)
        ax.set_title(title,fontsize=11,fontweight="bold")
    fig.suptitle("Velocity Models — Spyro FWI Camembert Demo",fontsize=14,fontweight="bold")
    plt.tight_layout()
    fig.savefig("figures/F03_velocity_models.png",dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig); print("    F03_velocity_models.png")


def fig_04_seismograms(obs_vx, obs_vz, label="Observed"):
    fig,axes=plt.subplots(2,2,figsize=(18,11))
    for row,(seis,comp) in enumerate([(obs_vx,"vx (P-wave dominant)"),
                                        (obs_vz,"vz (SV-wave dominant)")]):
        d=seis.copy()
        for i in range(N_recv): d[i]/=(np.max(np.abs(d[i]))+1e-30)
        im=axes[row,0].imshow(d,aspect="auto",
             extent=[0,t_ax[-1],N_recv,0],cmap="RdBu",vmin=-1,vmax=1)
        plt.colorbar(im,ax=axes[row,0],label="Norm. amp.",shrink=0.88)
        axes[row,0].set_xlabel("Time [s]"); axes[row,0].set_ylabel("Receiver")
        axes[row,0].set_title(f"[{comp}] Seismogram image",fontsize=11,fontweight="bold")
        ax2=axes[row,1]; ax2.set_facecolor("#0D1117")
        for ir in range(0,N_recv,3):
            tr=d[ir]*1.6
            ax2.plot(t_ax,ir+tr,"w-",lw=0.45,alpha=0.72)
            ax2.fill_between(t_ax,ir,ir+tr,where=(tr>0),color="#27AE60",alpha=0.28)
            ax2.fill_between(t_ax,ir,ir+tr,where=(tr<0),color="#E74C3C",alpha=0.28)
        ax2.set_xlim(0,t_ax[-1]); ax2.set_ylim(-2,N_recv+1)
        ax2.set_xlabel("Time [s]",color="w"); ax2.set_ylabel("Receiver",color="w")
        ax2.set_title(f"[{comp}] Wiggle traces",fontsize=11,fontweight="bold",color="w")
        ax2.tick_params(colors="w"); ax2.invert_yaxis()
        for sp in ax2.spines.values(): sp.set_color("#444")
    fig.suptitle(f"Seismograms — {label}\nDirect P + Anomaly Scatter + Boundary Reflections",
                 fontsize=13,fontweight="bold")
    plt.tight_layout()
    fig.savefig(f"figures/F04_seismograms_{label.replace(' ','_')}.png",
                dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig); print(f"    F04_seismograms_{label}.png")


def fig_05_convergence(J_hist, L2_hist, src_mf_hist, time_hist):
    mf=J_hist; iters=list(range(len(mf)))
    fig=plt.figure(figsize=(20,12))
    gs=GridSpec(2,3,figure=fig,hspace=0.45,wspace=0.38)

    # log-scale misfit
    ax1=fig.add_subplot(gs[0,:2])
    ax1.semilogy(iters,mf,"o-",color="#2E86C1",lw=2.5,ms=9,mfc="white",mew=2.5,zorder=3)
    ax1.fill_between(iters,mf,alpha=0.10,color="#2E86C1")
    for i,v in zip(iters,mf):
        if i%(max(1,len(mf)//6))==0:
            ax1.annotate(f"{v:.1e}",(i,v),textcoords="offset points",xytext=(4,6),
                          fontsize=8,color="#2E86C1")
    pct=100*(1-mf[-1]/mf[0])
    ax1.set_xlabel("Iteration",fontsize=13); ax1.set_ylabel("Misfit J(m) [log]",fontsize=13)
    ax1.set_title(f"FWI Convergence — {pct:.1f}% total misfit reduction",
                  fontsize=12,fontweight="bold")
    ax1.grid(True,which="both",alpha=0.35)

    # L2 error
    ax_l2=fig.add_subplot(gs[0,2])
    ax_l2.plot(range(len(L2_hist)),L2_hist,"s-",color="#8E44AD",lw=2,ms=7,mfc="white",mew=2)
    ax_l2.set_xlabel("Iteration",fontsize=11); ax_l2.set_ylabel("L₂ Vp error",fontsize=11)
    ax_l2.set_title("Relative L₂ Vp error vs true",fontsize=11,fontweight="bold")
    ax_l2.set_yscale("log"); ax_l2.grid(True,which="both",alpha=0.35)

    # per-source misfit
    if src_mf_hist:
        ax3=fig.add_subplot(gs[1,:2])
        cols=plt.cm.tab10(np.linspace(0,1,N_src))
        for si in range(N_src):
            vals=[src_mf_hist[k][si] for k in range(len(src_mf_hist))]
            ax3.semilogy(range(1,len(vals)+1),vals,"--",alpha=0.75,lw=1.8,
                          color=cols[si],label=f"Src{si+1}",marker="o",ms=5,mfc="white")
        ax3.semilogy(iters[1:],mf[1:],"-",color="k",lw=2.5,label="Total J",zorder=5)
        ax3.set_xlabel("Iteration"); ax3.set_ylabel("J per source [log]")
        ax3.set_title("Per-Source Misfit Breakdown",fontsize=11,fontweight="bold")
        ax3.legend(fontsize=8,ncol=3); ax3.grid(True,which="both",alpha=0.35)

    # time
    if time_hist:
        ax4=fig.add_subplot(gs[1,2])
        ax4.bar(range(1,len(time_hist)+1),time_hist,color="#E67E22",alpha=0.85,
                 edgecolor="k",lw=0.5)
        ax4.axhline(np.mean(time_hist),c="r",ls="--",
                     label=f"Mean={np.mean(time_hist):.1f}s")
        ax4.set_xlabel("Iteration"); ax4.set_ylabel("Wall-clock [s]")
        ax4.set_title("Compute time per iteration",fontsize=11,fontweight="bold")
        ax4.legend(); ax4.grid(axis="y",alpha=0.35)

    fig.suptitle("FWI Convergence Analysis — Spyro Camembert Simulation",
                 fontsize=14,fontweight="bold")
    plt.tight_layout()
    fig.savefig("figures/F05_convergence.png",dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig); print("    F05_convergence.png")


def fig_06_final_result(Vp_inv, Vs_inv, J_hist, L2_hist):
    dVp=Vp_inv-Vp_true; vr=np.percentile(np.abs(dVp),97)+1e-10
    vmin_v=Vp_true.min()*0.96; vmax_v=Vp_true.max()*1.02
    fig,axes=plt.subplots(2,3,figsize=(23,14))
    panels=[
        (Vp_true,"True Vp","RdYlBu_r",vmin_v,vmax_v),
        (Vp_init,"Initial Vp","RdYlBu_r",vmin_v,vmax_v),
        (Vp_inv, "Inverted Vp","RdYlBu_r",vmin_v,vmax_v),
        (Vs_true,"True Vs","RdYlGn_r",Vs_true.min()*0.96,Vs_true.max()*1.02),
        (Vs_init,"Initial Vs","RdYlGn_r",Vs_init.min()*0.96,Vs_init.max()*1.02),
        (dVp,"Residual ΔVp","RdBu",-vr,vr),
    ]
    for ax,(arr,title,cm,v0,v1) in zip(axes.flatten(),panels):
        im=ax.imshow(arr.T,origin="upper",aspect="equal",extent=EXT,
                      cmap=cm,vmin=v0,vmax=v1,interpolation="bilinear")
        plt.colorbar(im,ax=ax,label="[m/s]",shrink=0.88)
        ec="white" if "Resid" not in title else "black"
        _anom_circle(ax,ec); _srcs(ax); _recvs(ax)
        ax.set_xlabel("x[m]"); ax.set_ylabel("z[m]")
        ax.set_title(title,fontsize=12,fontweight="bold")
    L2i=npnorm(Vp_init-Vp_true)/npnorm(Vp_true)
    L2f=npnorm(Vp_inv-Vp_true)/npnorm(Vp_true)
    fig.suptitle(
        f"FWI Final Result — Spyro Camembert Recovery\n"
        f"L₂ Vp: {L2i:.4f} → {L2f:.4f}  ({100*(1-L2f/L2i):.1f}% reduction)  "
        f"Misfit: {J_hist[0]:.2e} → {J_hist[-1]:.2e}  ({100*(1-J_hist[-1]/J_hist[0]):.1f}% reduction)",
        fontsize=13,fontweight="bold")
    plt.tight_layout()
    fig.savefig("figures/F06_final_result.png",dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig); print("    F06_final_result.png")
    return L2i, L2f


def fig_07_profiles(Vp_inv):
    ix=int(round(anom["cx"]/dx)); iz=int(round(anom["cz"]/dz))
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(15,6))
    for arr,lbl,c,ls in [(Vp_true,"True","#1A237E","-"),
                          (Vp_init,"Initial","#888","--"),
                          (Vp_inv,"Inverted","#C62828","-")]:
        ax1.plot(arr[ix,:],z_ax,color=c,ls=ls,lw=2.2,label=lbl)
        ax2.plot(x_ax,arr[:,iz],color=c,ls=ls,lw=2.2,label=lbl)
    ax1.axhline(anom["cz"]-anom["R"],c="green",ls=":",lw=1.3,alpha=0.7)
    ax1.axhline(anom["cz"]+anom["R"],c="green",ls=":",lw=1.3,alpha=0.7,label="Anomaly")
    ax2.axvline(anom["cx"]-anom["R"],c="green",ls=":",lw=1.3,alpha=0.7)
    ax2.axvline(anom["cx"]+anom["R"],c="green",ls=":",lw=1.3,alpha=0.7)
    for ax in(ax1,ax2): ax.legend(fontsize=10); ax.grid(alpha=0.35)
    ax1.set_xlabel("Vp [m/s]",fontsize=12); ax1.set_ylabel("z [m]",fontsize=12)
    ax1.set_title(f"Vertical profile  x={anom['cx']:.0f}m",fontsize=12,fontweight="bold")
    ax1.invert_yaxis()
    ax2.set_xlabel("x [m]",fontsize=12); ax2.set_ylabel("Vp [m/s]",fontsize=12)
    ax2.set_title(f"Horizontal profile  z={anom['cz']:.0f}m",fontsize=12,fontweight="bold")
    fig.suptitle("1-D Velocity Profiles — True vs Initial vs Inverted",fontsize=13,fontweight="bold")
    plt.tight_layout()
    fig.savefig("figures/F07_profiles.png",dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig); print("    F07_profiles.png")


def fig_08_gradient_panel(gVp, iteration, kern):
    gmax=np.percentile(np.abs(gVp),97)+1e-30
    kmax=np.percentile(np.abs(kern),97)+1e-30
    fig,axes=plt.subplots(1,3,figsize=(22,7),facecolor="white")
    norm_g=TwoSlopeNorm(vmin=-gmax,vcenter=0,vmax=gmax)
    norm_k=TwoSlopeNorm(vmin=-kmax,vcenter=0,vmax=kmax)
    for ax,arr,title,nm in zip(axes,
            [gVp,kern,gaussian_filter(gVp,2.5)],
            [f"Raw gradient ∂J/∂Vp  (iter {iteration})",
             "Imaging kernel  K = ∫P_fwd·P_adj dt",
             "Smoothed gradient  (σ=2.5 cells)"],
            [norm_g,norm_k,norm_g]):
        im=ax.imshow(arr.T,origin="upper",aspect="equal",extent=EXT,
                      cmap="RdBu",norm=nm,interpolation="bilinear")
        plt.colorbar(im,ax=ax,shrink=0.88)
        _anom_circle(ax,"k"); _srcs(ax); _recvs(ax)
        ax.set_xlabel("x[m]"); ax.set_ylabel("z[m]")
        ax.set_title(title,fontsize=11,fontweight="bold")
    fig.suptitle("FWI Gradient — Adjoint-State Method  (Tarantola 1988)",
                 fontsize=13,fontweight="bold")
    plt.tight_layout()
    fig.savefig("figures/F08_gradient.png",dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig); print("    F08_gradient.png")


def fig_09_summary(Vp_inv, seisObs_vx, seisSyn_vx, J_hist, gVp):
    """One-page summary combining all key results."""
    fig=plt.figure(figsize=(22,14),facecolor="white")
    gs=GridSpec(3,4,figure=fig,hspace=0.50,wspace=0.38,
                left=0.05,right=0.97,top=0.92,bottom=0.05)

    vmin_v=Vp_true.min()*0.96; vmax_v=Vp_true.max()*1.02

    def _im(ax,arr,cm,v0,v1,title):
        im=ax.imshow(arr.T,origin="upper",aspect="equal",extent=EXT,
                      cmap=cm,vmin=v0,vmax=v1,interpolation="bilinear")
        plt.colorbar(im,ax=ax,shrink=0.85)
        _anom_circle(ax); _srcs(ax,"red"); _recvs(ax)
        ax.set_title(title,fontsize=10,fontweight="bold")
        ax.set_xlabel("x[m]",fontsize=8); ax.set_ylabel("z[m]",fontsize=8)

    _im(fig.add_subplot(gs[0,0]),Vp_true,"RdYlBu_r",vmin_v,vmax_v,"True Vp")
    _im(fig.add_subplot(gs[0,1]),Vp_init,"RdYlBu_r",vmin_v,vmax_v,"Initial Vp")
    _im(fig.add_subplot(gs[0,2]),Vp_inv,"RdYlBu_r",vmin_v,vmax_v,"Inverted Vp")

    ax_diff=fig.add_subplot(gs[0,3])
    dV=Vp_inv-Vp_true; vr=np.percentile(np.abs(dV),97)+1e-10
    nm=TwoSlopeNorm(vmin=-vr,vcenter=0,vmax=vr)
    im=ax_diff.imshow(dV.T,origin="upper",aspect="equal",extent=EXT,
                       cmap="RdBu",norm=nm,interpolation="bilinear")
    plt.colorbar(im,ax=ax_diff,shrink=0.85)
    _anom_circle(ax_diff,"k"); _srcs(ax_diff); _recvs(ax_diff)
    ax_diff.set_title("Residual ΔVp",fontsize=10,fontweight="bold")

    # Seismogram comparison
    ax_seis=fig.add_subplot(gs[1,:2])
    d=seisObs_vx.copy()
    for ir in range(N_recv): d[ir]/=(np.max(np.abs(d[ir]))+1e-30)
    im_s=ax_seis.imshow(d,aspect="auto",extent=[0,t_ax[-1],N_recv,0],
                          cmap="RdBu",vmin=-1,vmax=1)
    plt.colorbar(im_s,ax=ax_seis,label="Norm.",shrink=0.88)
    ax_seis.set_xlabel("Time [s]",fontsize=9); ax_seis.set_ylabel("Receiver",fontsize=9)
    ax_seis.set_title("Observed seismograms (vx)",fontsize=10,fontweight="bold")

    # Convergence
    ax_conv=fig.add_subplot(gs[1,2:])
    mf=J_hist
    ax_conv.semilogy(range(len(mf)),mf,"o-",color="#2E86C1",lw=2.5,ms=8,
                      mfc="white",mew=2.5)
    ax_conv.fill_between(range(len(mf)),mf,alpha=0.10,color="#2E86C1")
    ax_conv.set_xlabel("Iteration",fontsize=11); ax_conv.set_ylabel("Misfit J(m)",fontsize=11)
    ax_conv.set_title(f"Convergence — {100*(1-mf[-1]/mf[0]):.1f}% reduction",
                       fontsize=11,fontweight="bold")
    ax_conv.grid(True,which="both",alpha=0.35)

    # Gradient
    ax_grad=fig.add_subplot(gs[2,:2])
    gmax=np.percentile(np.abs(gVp),97)+1e-30
    nm=TwoSlopeNorm(vmin=-gmax,vcenter=0,vmax=gmax)
    im_g=ax_grad.imshow(gVp.T,origin="upper",aspect="equal",extent=EXT,
                          cmap="RdBu",norm=nm,interpolation="bilinear")
    plt.colorbar(im_g,ax=ax_grad,label="∂J/∂Vp",shrink=0.85)
    _anom_circle(ax_grad); _srcs(ax_grad); _recvs(ax_grad)
    ax_grad.set_title("Adjoint gradient ∂J/∂Vp  (imaging condition)",
                       fontsize=10,fontweight="bold")

    # Profile
    ax_prof=fig.add_subplot(gs[2,2:])
    ix=int(round(anom["cx"]/dx))
    for arr,lbl,c,ls in [(Vp_true,"True","#1A237E","-"),
                          (Vp_init,"Initial","#888","--"),
                          (Vp_inv,"Inverted","#C62828","-")]:
        ax_prof.plot(arr[ix,:],z_ax,color=c,ls=ls,lw=2,label=lbl)
    ax_prof.axhline(anom["cz"]-anom["R"],c="green",ls=":",lw=1.2)
    ax_prof.axhline(anom["cz"]+anom["R"],c="green",ls=":",lw=1.2,label="Anomaly")
    ax_prof.invert_yaxis()
    ax_prof.set_xlabel("Vp [m/s]",fontsize=11); ax_prof.set_ylabel("z [m]",fontsize=11)
    ax_prof.set_title(f"Vertical profile  x={anom['cx']:.0f}m",fontsize=11,fontweight="bold")
    ax_prof.legend(fontsize=9); ax_prof.grid(alpha=0.35)

    L2i=npnorm(Vp_init-Vp_true)/npnorm(Vp_true)
    L2f=npnorm(Vp_inv-Vp_true)/npnorm(Vp_true)
    fig.suptitle(
        "Spyro FWI — Full Summary  ●  Camembert Anomaly Recovery\n"
        f"L₂ Vp: {L2i:.3f}→{L2f:.3f}  ({100*(1-L2f/L2i):.1f}% reduction)  "
        f"Misfit: {mf[0]:.2e}→{mf[-1]:.2e}  ({100*(1-mf[-1]/mf[0]):.1f}% reduction)",
        fontsize=13,fontweight="bold")
    fig.savefig("figures/F09_full_summary.png",dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig); print("    F09_full_summary.png")


# ══════════════════════════════════════════════════════════════════════════════
# §16  EXCEL + CSV TABLES
# ══════════════════════════════════════════════════════════════════════════════
def write_tables(J_hist, L2_hist, time_hist, src_mf_hist,
                 Vp_inv, Vp_true, Vp_init):
    """Full iteration table + model comparison CSV + Excel workbook with chart."""

    # ── CSV ───────────────────────────────────────────────────────────────────
    csv_path="results/fwi_iterations.csv"
    with open(csv_path,"w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["Iteration","Misfit_J","J_reduction_%","L2_Vp_error",
                     "L2_reduction_%","Wall_s","Src1_J","Src2_J","Src3_J","Src4_J","Src5_J"])
        for k,J in enumerate(J_hist):
            red_J  = 100*(1-J/J_hist[0])
            red_L2 = 100*(1-L2_hist[k]/L2_hist[0]) if k<len(L2_hist) else 0
            t_s    = time_hist[k-1] if k>0 and k-1<len(time_hist) else 0
            smf    = src_mf_hist[k-1] if k>0 and k-1<len(src_mf_hist) else [0]*N_src
            w.writerow([k,f"{J:.6e}",f"{red_J:.3f}",
                         f"{L2_hist[k] if k<len(L2_hist) else L2_hist[-1]:.5f}",
                         f"{red_L2:.3f}",f"{t_s:.2f}"]
                        +[f"{v:.3e}" for v in smf])
    print(f"    CSV: {csv_path}")

    # ── XLSX ──────────────────────────────────────────────────────────────────
    wb   = openpyxl.Workbook()
    hdr_fill = PatternFill("solid",fgColor="1F4E79")
    hdr_font = Font(color="FFFFFF",bold=True,size=11)
    alt_fill = PatternFill("solid",fgColor="D6E4F0")
    border   = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"),  bottom=Side(style="thin"))

    def _style_hdr(cell):
        cell.fill=hdr_fill; cell.font=hdr_font
        cell.alignment=Alignment(horizontal="center",vertical="center")
        cell.border=border

    def _style_row(cell, alt=False):
        if alt: cell.fill=alt_fill
        cell.border=border
        cell.alignment=Alignment(horizontal="center")

    # ── Sheet 1: iteration history ────────────────────────────────────────────
    ws1 = wb.active; ws1.title="Iteration History"
    hdrs=["Iteration","Misfit J(m)","J Reduction %","L₂ Vp Error",
          "L₂ Reduction %","Wall-clock [s]"]+[f"Src{i+1} J" for i in range(N_src)]
    ws1.row_dimensions[1].height=22
    for ci,h in enumerate(hdrs,1):
        c=ws1.cell(1,ci,h); _style_hdr(c)
        ws1.column_dimensions[get_column_letter(ci)].width=16

    for k,J in enumerate(J_hist):
        row=k+2; alt=(k%2==0)
        vals=[k,J,100*(1-J/J_hist[0]),
              L2_hist[k] if k<len(L2_hist) else L2_hist[-1],
              100*(1-L2_hist[min(k,len(L2_hist)-1)]/L2_hist[0]),
              time_hist[k-1] if k>0 and k-1<len(time_hist) else 0]
        vals+= src_mf_hist[k-1] if k>0 and k-1<len(src_mf_hist) else [0]*N_src
        for ci,v in enumerate(vals,1):
            c=ws1.cell(row,ci,round(v,6) if isinstance(v,float) else v)
            _style_row(c,alt)
            if ci==3 or ci==5:  # reduction columns — colour scale
                pct=float(v) if isinstance(v,(int,float)) else 0
                grn=min(255,int(100+pct*1.5))
                c.fill=PatternFill("solid",fgColor=f"00{grn:02X}00")
                c.font=Font(color="FFFFFF",bold=True)

    # convergence chart
    chart1=LineChart(); chart1.title="FWI Convergence — Misfit J(m)"
    chart1.style=10; chart1.y_axis.title="J(m)"; chart1.x_axis.title="Iteration"
    chart1.width=20; chart1.height=12
    data=Reference(ws1,min_col=2,min_row=1,max_row=len(J_hist)+1)
    chart1.add_data(data,titles_from_data=True)
    chart1.series[0].graphicalProperties.line.solidFill="2E86C1"
    chart1.series[0].graphicalProperties.line.width=20000
    ws1.add_chart(chart1,"H2")

    # ── Sheet 2: model comparison ─────────────────────────────────────────────
    ws2=wb.create_sheet("Model Comparison")
    cx_i=int(round(anom["cx"]/dx)); cz_i=int(round(anom["cz"]/dz))
    ws2.cell(1,1,"Model comparison at Camembert centre "
             f"({anom['cx']:.0f},{anom['cz']:.0f})m").font=Font(bold=True,size=12)
    ws2.merge_cells("A1:D1")
    hdrs2=["Metric","True model","Initial model","Inverted model"]
    for ci,h in enumerate(hdrs2,1):
        c=ws2.cell(3,ci,h); _style_hdr(c); ws2.column_dimensions[get_column_letter(ci)].width=22
    rows2=[
        ["Vp at anomaly centre [m/s]",
         round(float(Vp_true[cx_i,cz_i]),1),
         round(float(Vp_init[cx_i,cz_i]),1),
         round(float(Vp_inv[cx_i,cz_i]),1)],
        ["Vp background [m/s]", Vbg, Vbg, round(float(np.mean(Vp_inv)),1)],
        ["Anomaly contrast [%]",
         round(100*(Vp_true[cx_i,cz_i]-Vbg)/Vbg,2),0,
         round(100*(Vp_inv[cx_i,cz_i]-Vbg)/Vbg,2)],
        ["Global L₂ Vp error",
         0.0,
         round(npnorm(Vp_init-Vp_true)/npnorm(Vp_true),4),
         round(npnorm(Vp_inv-Vp_true)/npnorm(Vp_true),4)],
        ["Misfit J(m)",0,round(J_hist[0],6),round(J_hist[-1],6)],
        ["Misfit reduction %",100,0,round(100*(1-J_hist[-1]/J_hist[0]),2)],
        ["RMS Vp error [m/s]",0,
         round(float(np.sqrt(np.mean((Vp_init-Vp_true)**2))),1),
         round(float(np.sqrt(np.mean((Vp_inv-Vp_true)**2))),1)],
    ]
    for ri,row in enumerate(rows2,4):
        for ci,v in enumerate(row,1):
            c=ws2.cell(ri,ci,v); _style_row(c,ri%2==0)

    # ── Sheet 3: per-receiver misfit ─────────────────────────────────────────
    ws3=wb.create_sheet("Per-Receiver Misfit")
    hdrs3=["Receiver","x [m]","Initial misfit","Final misfit","Reduction %"]
    for ci,h in enumerate(hdrs3,1):
        c=ws3.cell(1,ci,h); _style_hdr(c); ws3.column_dimensions[get_column_letter(ci)].width=18

    xlsx_path="results/fwi_results.xlsx"
    wb.save(xlsx_path)
    print(f"    XLSX: {xlsx_path}")


# ══════════════════════════════════════════════════════════════════════════════
# §17  MAIN  —  COMPLETE FWI PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
def main():
    t_wall = time.time()

    # ─ §17a  Setup figures ──────────────────────────────────────────────────
    print("\n── Setup figures ─────────────────────────────────────────────────")
    fig_01_setup()
    fig_02_ricker()
    fig_03_models()

    # ─ §17b  Observed data (all sources, true model) ────────────────────────
    print("\n── Collecting observed data (true model, all sources) ─────────────")
    obs_data = []
    obs_snaps_all = []
    for isrc in range(N_src):
        wave_obs = ElasticWave(Vp_true, Vs_true, rho.copy())
        pvd_w    = PVDWriter(f"pvd/forward_true_src{isrc+1}")
        sVx, sVz, snps, _ = wave_obs.forward(
            ([src_xi[isrc]], [src_zi[isrc]]), src_wav,
            pvd_writer=pvd_w, snap_interval=max(1,nt//12))
        obs_data.append((sVx, sVz))
        obs_snaps_all.append(snps)
        print(f"    Src{isrc+1}  max|vx|={np.max(np.abs(sVx)):.3e}")

    fig_04_seismograms(obs_data[2][0], obs_data[2][1], label="Observed_Src3")

    # ─ §17c  Forward wavefield animation (central source, true model) ───────
    print("\n── Forward wavefield GIF (true model, central source) ─────────────")
    fwd_frames = gen_forward_frames(obs_snaps_all[2], 2, Vp_true, label="true")
    make_gif(fwd_frames, "results/A1_forward_wavefield.gif", fps=12)

    # ─ §17d  FWI loop ────────────────────────────────────────────────────────
    print(f"\n── FWI Inversion ({model['inversion']['max_iter']} iterations) ──")
    Vp_cur = Vp_init.copy()
    Vs_cur = Vp_cur / np.sqrt(3.0)
    Vp_min = model["inversion"]["Vp_min"]
    Vp_max = model["inversion"]["Vp_max"]
    sig    = model["inversion"]["gradient_smoothing_sigma"]

    # track everything
    J_hist=[]; L2_hist=[]; time_hist=[]; src_mf_hist=[]
    model_frames=[]; seis_frames=[]; adj_frames_all=[]
    Vp_evolution=[]
    gVp_save = None; kern_save = None

    # compute J0
    wave_j0 = ElasticWave(Vp_cur, Vs_cur, rho.copy())
    J0_total=0.0
    for isrc in range(N_src):
        sVx,sVz,_,_ = wave_j0.forward(([src_xi[isrc]],[src_zi[isrc]]),src_wav)
        Jk,_,_=WaveformMisfit.compute(obs_data[isrc][0],obs_data[isrc][1],sVx,sVz)
        J0_total+=Jk
    L2_0 = npnorm(Vp_cur-Vp_true)/npnorm(Vp_true)
    J_hist.append(J0_total); L2_hist.append(L2_0)
    print(f"  Iter  0  J={J0_total:.4e}  L₂={L2_0:.4f}  (initial)")

    # generate initial model frame
    m0_path = gen_model_frame(Vp_cur,Vp_true,0,J0_total,J0_total,L2_0)
    model_frames.append(m0_path); Vp_evolution.append(Vp_cur.copy())

    opt_Vp = LBFGS(m=model["inversion"]["lbfgs_memory"])
    opt_Vs = LBFGS(m=model["inversion"]["lbfgs_memory"])
    Vp_prev=Vs_prev=gVp_prev=gVs_prev=None

    n_iters = model["inversion"]["max_iter"]
    for k in range(n_iters):
        t0k = time.time()
        GVp=np.zeros((Nx,Nz)); GVs=np.zeros((Nx,Nz))
        J_total=0.0; src_mf=[]
        adj_frames_iter=[]

        for isrc in range(N_src):
            # forward solve
            wave_k = ElasticWave(Vp_cur, Vs_cur, rho.copy())
            pvd_syn = PVDWriter(f"pvd/synthetic_iter{k+1:02d}_src{isrc+1}") \
                      if k==0 else None
            sVx,sVz,snps_k,Pstore = wave_k.forward(
                ([src_xi[isrc]],[src_zi[isrc]]), src_wav,
                store_pressure=True,
                pvd_writer=pvd_syn if k==0 else None,
                snap_interval=max(1,nt//12))

            Js,res_vx,res_vz = WaveformMisfit.compute(
                obs_data[isrc][0],obs_data[isrc][1],sVx,sVz)
            J_total+=Js; src_mf.append(Js)

            # adjoint solve
            gVp,gVs,kern,snps_adj=wave_k.adjoint(res_vx,res_vz,Pstore,
                                                   snap_interval=max(1,nt//8))
            GVp+=gVp; GVs+=gVs

            # save first source adjoint + gradient for GIF
            if isrc==2 and k<3:
                adj_f = gen_adjoint_frames(snps_adj, gaussian_filter(gVp,sig), k+1)
                make_gif(adj_f, f"results/A2_adjoint_iter{k+1:02d}.gif", fps=5)

            if k==0 and isrc==2:
                gVp_save=gVp.copy(); kern_save=kern.copy()

        # normalise gradient
        g_abs_max = max(np.max(np.abs(GVp)), np.max(np.abs(GVs)), 1e-30)
        GVp /= g_abs_max;  GVs /= g_abs_max

        # L-BFGS direction
        if Vp_prev is not None:
            opt_Vp.update(Vp_cur,Vp_prev,GVp,gVp_prev)
            opt_Vs.update(Vs_cur,Vs_prev,GVs,gVs_prev)
        pVp = opt_Vp.direction(GVp)
        pVs = opt_Vs.direction(GVs)

        # Armijo line search
        alpha = model["inversion"]["step_length"]
        for ls in range(16):
            Vp_t=np.clip(Vp_cur+alpha*pVp,Vp_min,Vp_max)
            Vs_t=np.clip(Vs_cur+alpha*pVs,Vp_min/np.sqrt(3),Vp_max/np.sqrt(3))
            J_t=0.0
            for isrc in range(N_src):
                wave_t=ElasticWave(Vp_t,Vs_t,rho.copy())
                sVx_t,sVz_t,_,_=wave_t.forward(([src_xi[isrc]],[src_zi[isrc]]),src_wav)
                Jt_s,_,_=WaveformMisfit.compute(obs_data[isrc][0],obs_data[isrc][1],sVx_t,sVz_t)
                J_t+=Jt_s
            gp=np.sum(GVp*pVp)+np.sum(GVs*pVs)
            if J_t <= J_total + 1e-4*alpha*gp: break
            alpha *= 0.5

        Vp_prev=Vp_cur.copy(); Vs_prev=Vs_cur.copy()
        gVp_prev=GVp.copy();    gVs_prev=GVs.copy()
        Vp_cur=np.clip(Vp_cur+alpha*pVp,Vp_min,Vp_max)
        Vs_cur=np.clip(Vs_cur+alpha*pVs,Vp_min/np.sqrt(3),Vp_max/np.sqrt(3))

        L2_k = npnorm(Vp_cur-Vp_true)/npnorm(Vp_true)
        elapsed = time.time()-t0k
        J_hist.append(J_t); L2_hist.append(L2_k)
        time_hist.append(elapsed); src_mf_hist.append(src_mf)
        red = 100*(1-J_t/J0_total)

        print(f"  Iter {k+1:2d}  J={J_t:.4e}  α={alpha:.2f}  ls={ls+1}  "
              f"red={red:.1f}%  L₂={L2_k:.4f}  t={elapsed:.1f}s")

        # per-iteration frames
        mp = gen_model_frame(Vp_cur,Vp_true,k+1,J_t,J0_total,L2_k)
        model_frames.append(mp); Vp_evolution.append(Vp_cur.copy())

        # seismogram comparison frame (central source)
        wave_seis=ElasticWave(Vp_cur,Vs_cur,rho.copy())
        sVx_plot,sVz_plot,_,_=wave_seis.forward(([src_xi[2]],[src_zi[2]]),src_wav)
        sp = gen_seismogram_frame(obs_data[2][0],sVx_plot,k+1,J_t,J0_total)
        seis_frames.append(sp)

        # write synthetic model PVD each iteration
        pvd_model=PVDWriter(f"pvd/Vp_model_iter{k+1:02d}")
        pvd_model.write({"Vp":Vp_cur,"Vs":Vs_cur,"dVp":Vp_cur-Vp_true},t=float(k+1),idx=0)
        pvd_model.close()

    # ─ §17e  Final PVD: inverted model ──────────────────────────────────────
    pvd_final = PVDWriter("pvd/inverted_model_final")
    pvd_final.write({"Vp":Vp_cur,"Vs":Vs_cur,
                     "dVp":Vp_cur-Vp_true,"Vp_true":Vp_true},t=0.0,idx=0)
    pvd_final.close()

    # ─ §17f  Compile GIFs ────────────────────────────────────────────────────
    print("\n── Compiling GIFs ────────────────────────────────────────────────")
    make_gif(model_frames, "results/A3_model_evolution.gif", fps=2)
    make_gif(seis_frames,  "results/A4_seismogram_convergence.gif", fps=3)

    # ─ §17g  Publication figures ─────────────────────────────────────────────
    print("\n── Publication figures ────────────────────────────────────────────")
    fig_04_seismograms(sVx_plot, sVz_plot, label="Synthetic_Final")
    fig_05_convergence(J_hist, L2_hist, src_mf_hist, time_hist)
    L2i, L2f = fig_06_final_result(Vp_cur, Vs_cur, J_hist, L2_hist)
    fig_07_profiles(Vp_cur)
    if gVp_save is not None:
        fig_08_gradient_panel(gVp_save, 1, kern_save)
    # final observed seismogram (already computed above)
    wave_fin=ElasticWave(Vp_cur,Vs_cur,rho.copy())
    sVx_fin,sVz_fin,snps_fin,_ = wave_fin.forward(
        ([src_xi[2]],[src_zi[2]]),src_wav,snap_interval=max(1,nt//12))
    fig_09_summary(Vp_cur, obs_data[2][0], sVx_fin, J_hist,
                   gVp_save if gVp_save is not None else np.zeros((Nx,Nz)))

    # ─ §17h  Tables ──────────────────────────────────────────────────────────
    print("\n── Tables ────────────────────────────────────────────────────────")
    write_tables(J_hist, L2_hist, time_hist, src_mf_hist,
                 Vp_cur, Vp_true, Vp_init)

    # ─ §17i  Final summary ───────────────────────────────────────────────────
    t_total = time.time()-t_wall
    print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║  COMPLETE — Spyro FWI Camembert Simulation
╠══════════════════════════════════════════════════════════════════════╣
║  Total runtime       : {t_total:.0f} s
║  Initial misfit J₀   : {J_hist[0]:.4e}
║  Final   misfit J_N  : {J_hist[-1]:.4e}
║  Misfit reduction    : {100*(1-J_hist[-1]/J_hist[0]):.1f}%
║  L₂ Vp (init→final) : {L2i:.4f} → {L2f:.4f}  ({100*(1-L2f/L2i):.1f}% reduction)
║
║  GIF animations → results/
║    A1_forward_wavefield.gif      wave expansion to all boundaries
║    A2_adjoint_iter01-03.gif      adjoint back-propagation
║    A3_model_evolution.gif        Vp updating every iteration
║    A4_seismogram_convergence.gif obs vs syn converging
║
║  Figures → figures/  (F01–F09)
║  PVD     → pvd/      (open *.pvd in ParaView → Play)
║  Tables  → results/fwi_iterations.csv
║             results/fwi_results.xlsx  (with convergence chart)
╚══════════════════════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    main()
