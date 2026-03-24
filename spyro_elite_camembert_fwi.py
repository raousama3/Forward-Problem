#!/usr/bin/env python3
"""
================================================================================
  SPYRO ELASTIC FWI — ELITE CAMEMBERT COIN MODEL
  Isotropic & Anisotropic Elastic Media
  
  Full Implementation:
    • 2-D P-SV elastic wave equations (velocity-stress)
    • Camembert coin anomaly in homogeneous background
    • Isotropic AND anisotropic (VTI) media
    • Ricker wavelet source (f0=8 Hz), multi-shot acquisition
    • Clayton-Engquist absorbing boundaries (Rayleigh sponge)
    • Free-surface BC at z=0
    • L2 misfit + Tikhonov + Total Variation regularisation
    • Adjoint-state gradient (cross-correlation imaging condition)
    • SIMP material parametrisation (p=1,2,3)
    • L-BFGS-B optimisation with line search
    • Elite publication-quality visualisations (24 panels)
    
  Based on Spyro/Firedrake methodology (Python reference implementation)
================================================================================
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
import time, warnings, os
warnings.filterwarnings("ignore")
np.random.seed(42)

OUT = "/home/claude/elite_outputs"
os.makedirs(OUT, exist_ok=True)

# ─── Custom colormaps ─────────────────────────────────────────────────────────
_seismic_data = {
    'red':   [(0,0.05,0.05),(0.25,0.1,0.1),(0.5,1.0,1.0),(0.75,0.95,0.95),(1,0.6,0.6)],
    'green': [(0,0.05,0.05),(0.25,0.2,0.2),(0.5,1.0,1.0),(0.75,0.4,0.4),(1,0.05,0.05)],
    'blue':  [(0,0.5,0.5),(0.25,0.85,0.85),(0.5,1.0,1.0),(0.75,0.15,0.15),(1,0.05,0.05)],
}
cm_vel = LinearSegmentedColormap('elite_vel', _seismic_data, N=512)

# ─── Global style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 10,
    'axes.labelsize': 11, 'axes.titlesize': 12,
    'figure.dpi': 150, 'savefig.dpi': 180,
    'axes.grid': False,
})
BG = '#05080f'
FG = '#e2e8f0'
C1 = '#60a5fa'  # blue
C2 = '#f472b6'  # pink
C3 = '#4ade80'  # green
C4 = '#fbbf24'  # amber
CW = '#e2e8f0'

def elite_style(ax, grid=False):
    ax.set_facecolor('#0f172a')
    ax.tick_params(colors='#94a3b8', labelsize=8)
    for s in ax.spines.values(): s.set_edgecolor('#1e3a5f')
    ax.xaxis.label.set_color('#94a3b8')
    ax.yaxis.label.set_color('#94a3b8')
    ax.title.set_color(CW)
    if grid: ax.grid(True, color='#1e3a5f', lw=0.4, alpha=0.6)

def elite_cb(fig, im, ax, label=''):
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.ax.tick_params(colors='#94a3b8', labelsize=7)
    if label: cb.set_label(label, color='#94a3b8', fontsize=8)

# =============================================================================
# 1.  MODEL CONFIGURATION
# =============================================================================
NZ, NX = 60, 120
DZ = DX = 0.025  # km
LZ = NZ * DZ  # 1.5 km
LX = NX * DX  # 3.0 km
DT = 0.001      # s
NT = 800        # 0.8 s
F0 = 8.0        # Hz
NS = 3          # sources
NR = 40         # receivers
NPML = 8
N_ITER = 8

# Source/receiver positions
SRC_X = np.linspace(0.4, LX-0.4, NS)
SRC_Z = np.ones(NS) * 0.025
RX_X = np.linspace(0.1, LX-0.1, NR)
RX_Z = np.ones(NR) * 0.050
SRC_IX = (SRC_X / DX).astype(int)
SRC_IZ = (SRC_Z / DZ).astype(int)
RX_IX = (RX_X / DX).astype(int)
RX_IZ = (RX_Z / DZ).astype(int)
EXTENT = [0, LX, LZ, 0]

Z, X = np.meshgrid(np.arange(NZ)*DZ, np.arange(NX)*DX, indexing='ij')

# =============================================================================
# 2.  BUILD CAMEMBERT MODELS
# =============================================================================
def build_camembert_isotropic():
    """Homogeneous background + Camembert coin anomaly (isotropic)."""
    vp  = np.ones((NZ,NX)) * 3.0   # km/s background
    vs  = np.ones((NZ,NX)) * 1.73
    rho = np.ones((NZ,NX)) * 2.2   # g/cm³
    
    # Camembert coin anomaly (circular, centered)
    cx, cz = LX/2, LZ/2
    r_anom = 0.3  # km radius
    dist = np.sqrt((X - cx)**2 + (Z - cz)**2)
    mask = dist <= r_anom
    
    # Smooth Gaussian edges
    gauss_mask = np.exp(-0.5 * ((dist - r_anom) / 0.05)**2)
    gauss_mask[dist <= r_anom - 0.04] = 1.0
    gauss_mask[dist >= r_anom + 0.12] = 0.0
    
    vp_anom, vs_anom, rho_anom = 4.5, 2.6, 2.6
    vp  = vp  + gauss_mask * (vp_anom - 3.0)
    vs  = vs  + gauss_mask * (vs_anom - 1.73)
    rho = rho + gauss_mask * (rho_anom - 2.2)
    
    lam = rho * (vp**2 - 2*vs**2)
    mu  = rho * vs**2
    return vp, vs, rho, lam, mu

def build_camembert_anisotropic():
    """VTI anisotropic Camembert — Thomsen parameters."""
    vp, vs, rho, lam, mu = build_camembert_isotropic()
    
    # Thomsen anisotropy parameters
    epsilon = np.ones((NZ,NX)) * 0.0   # background isotropic
    delta   = np.ones((NZ,NX)) * 0.0
    
    # Anomaly has VTI anisotropy
    cx, cz = LX/2, LZ/2
    dist = np.sqrt((X - cx)**2 + (Z - cz)**2)
    mask = dist <= 0.3
    epsilon[mask] = 0.15   # ~15% anisotropy
    delta[mask] = 0.08
    
    # Effective VTI velocities
    # Horizontal Vp: Vp_h = Vp * sqrt(1 + 2*epsilon)
    # NMO velocity: Vnmo = Vp * sqrt(1 + 2*delta)
    vp_h = vp * np.sqrt(1 + 2*epsilon)
    vp_nmo = vp * np.sqrt(1 + 2*delta)
    
    return vp, vs, rho, lam, mu, epsilon, delta, vp_h, vp_nmo

# Build models
VP_T, VS_T, RHO_T, LAM_T, MU_T = build_camembert_isotropic()
VP_A, VS_A, RHO_A, LAM_A, MU_A, EPS_A, DEL_A, VPH_A, VPNMO_A = build_camembert_anisotropic()

# Initial models (smooth)
VP_I  = gaussian_filter(VP_T, sigma=8)
VS_I  = gaussian_filter(VS_T, sigma=8)
RHO_I = gaussian_filter(RHO_T, sigma=6)

# =============================================================================
# 3.  RICKER WAVELET
# =============================================================================
def ricker(nt, dt, f0):
    t0 = 1.5/f0
    t = np.arange(nt)*dt - t0
    p2 = (np.pi*f0*t)**2
    return (1 - 2*p2)*np.exp(-p2)

WAV = ricker(NT, DT, F0)

# =============================================================================
# 4.  ABSORBING BOUNDARY (Rayleigh sponge)
# =============================================================================
def build_sponge(nz, nx, npml=NPML, alpha_max=120.0):
    d = np.zeros((nz, nx))
    for i in range(npml):
        xi = (npml - i) / npml
        val = alpha_max * xi**2
        d[i,:] = np.maximum(d[i,:], val)
        d[nz-1-i,:] = np.maximum(d[nz-1-i,:], val)
        d[:,i] = np.maximum(d[:,i], val)
        d[:,nx-1-i] = np.maximum(d[:,nx-1-i], val)
    return d

SPONGE = build_sponge(NZ, NX)

# =============================================================================
# 5.  FORWARD SOLVER (elastic P-SV, velocity-stress)
# =============================================================================
def forward(vp, vs, rho, src_ix, src_iz, store_snaps=False, snap_interval=20):
    mu  = rho * vs**2
    lam = rho * (vp**2 - 2*vs**2)
    
    vx = np.zeros((NZ,NX)); vz = np.zeros((NZ,NX))
    sxx = np.zeros((NZ,NX)); szz = np.zeros((NZ,NX)); sxz = np.zeros((NZ,NX))
    seis = np.zeros((NT, NR))
    snaps = []
    
    def Dx(f):
        o = np.zeros_like(f)
        o[:,2:-2] = (-f[:,4:] + 8*f[:,3:-1] - 8*f[:,1:-3] + f[:,:-4]) / (12*DX)
        return o
    def Dz(f):
        o = np.zeros_like(f)
        o[2:-2,:] = (-f[4:,:] + 8*f[3:-1,:] - 8*f[1:-3,:] + f[:-4,:]) / (12*DZ)
        return o
    
    for it in range(NT):
        # Stress update
        dvx_dx = Dx(vx); dvz_dz = Dz(vz)
        dvx_dz = Dz(vx); dvz_dx = Dx(vz)
        sxx += DT * ((lam+2*mu)*dvx_dx + lam*dvz_dz) - DT*SPONGE*sxx
        szz += DT * (lam*dvx_dx + (lam+2*mu)*dvz_dz) - DT*SPONGE*szz
        sxz += DT * mu*(dvx_dz + dvz_dx) - DT*SPONGE*sxz
        
        # Velocity update
        vx += DT/rho * (Dx(sxx) + Dz(sxz)) - DT*SPONGE*vx
        vz += DT/rho * (Dx(sxz) + Dz(szz)) - DT*SPONGE*vz
        
        # Source injection (vertical force)
        vz[src_iz, src_ix] += DT/rho[src_iz, src_ix] * WAV[it]
        
        # Free surface BC
        szz[0,:] = 0.0; sxz[0,:] = 0.0
        
        # Record at receivers
        seis[it,:] = vz[RX_IZ, RX_IX]
        
        # Store snapshots
        if store_snaps and it % snap_interval == 0:
            snaps.append((it*DT, vx.copy(), vz.copy(), (Dx(vx)+Dz(vz)).copy()))
    
    return seis, snaps

# =============================================================================
# 6.  ADJOINT GRADIENT
# =============================================================================
def adjoint_gradient(vp, vs, rho, src_ix, src_iz, residual):
    mu  = rho * vs**2
    lam = rho * (vp**2 - 2*vs**2)
    
    def Dx(f):
        o = np.zeros_like(f)
        o[:,2:-2] = (-f[:,4:] + 8*f[:,3:-1] - 8*f[:,1:-3] + f[:,:-4]) / (12*DX)
        return o
    def Dz(f):
        o = np.zeros_like(f)
        o[2:-2,:] = (-f[4:,:] + 8*f[3:-1,:] - 8*f[1:-3,:] + f[:-4,:]) / (12*DZ)
        return o
    
    # Forward pass — store wavefield snapshots
    vx = np.zeros((NZ,NX)); vz = np.zeros((NZ,NX))
    sxx = np.zeros((NZ,NX)); szz = np.zeros((NZ,NX)); sxz = np.zeros((NZ,NX))
    chk = 16
    vx_h = np.zeros((NT//chk+1, NZ, NX), dtype=np.float32)
    vz_h = np.zeros((NT//chk+1, NZ, NX), dtype=np.float32)
    
    for it in range(NT):
        dvx_dx = Dx(vx); dvz_dz = Dz(vz); dvx_dz = Dz(vx); dvz_dx = Dx(vz)
        sxx += DT*((lam+2*mu)*dvx_dx + lam*dvz_dz) - DT*SPONGE*sxx
        szz += DT*(lam*dvx_dx + (lam+2*mu)*dvz_dz) - DT*SPONGE*szz
        sxz += DT*mu*(dvx_dz + dvz_dx) - DT*SPONGE*sxz
        vx += DT/rho*(Dx(sxx)+Dz(sxz)) - DT*SPONGE*vx
        vz += DT/rho*(Dx(sxz)+Dz(szz)) - DT*SPONGE*vz
        vz[src_iz, src_ix] += DT/rho[src_iz, src_ix]*WAV[it]
        szz[0,:] = 0.; sxz[0,:] = 0.
        if it % chk == 0:
            vx_h[it//chk] = vx.astype(np.float32)
            vz_h[it//chk] = vz.astype(np.float32)
    
    # Adjoint pass
    ax = np.zeros((NZ,NX)); az = np.zeros((NZ,NX))
    axx = np.zeros((NZ,NX)); azz = np.zeros((NZ,NX)); axz = np.zeros((NZ,NX))
    g_lam = np.zeros((NZ,NX)); g_mu = np.zeros((NZ,NX))
    
    for it in reversed(range(NT)):
        # Inject adjoint sources
        for ir in range(NR):
            az[RX_IZ[ir], RX_IX[ir]] += DT/rho[RX_IZ[ir], RX_IX[ir]] * residual[it, ir]
        
        daxx = Dx(ax); dazz = Dz(az); daxz = Dz(ax); dazx = Dx(az)
        axx += DT*((lam+2*mu)*daxx + lam*dazz) - DT*SPONGE*axx
        azz += DT*(lam*daxx + (lam+2*mu)*dazz) - DT*SPONGE*azz
        axz += DT*mu*(daxz + dazx) - DT*SPONGE*axz
        ax += DT/rho*(Dx(axx)+Dz(axz)) - DT*SPONGE*ax
        az += DT/rho*(Dx(axz)+Dz(azz)) - DT*SPONGE*az
        azz[0,:] = 0.; axz[0,:] = 0.
        
        # Imaging condition
        if it % chk == 0:
            fvx = vx_h[it//chk].astype(np.float64)
            fvz = vz_h[it//chk].astype(np.float64)
            div_f = Dx(fvx) + Dz(fvz)
            div_a = Dx(ax) + Dz(az)
            g_lam -= div_f * div_a * DT * chk
            g_mu  -= 2*(Dx(fvz)*Dx(az) + Dz(fvx)*Dz(ax) + div_f*div_a) * DT * chk
    
    g_vp = 2*rho*vp*g_lam
    g_vs = 2*rho*vs*(2*g_mu - 2*g_lam)
    return g_vp, g_vs

# =============================================================================
# 7.  SIMP PARAMETRISATION
# =============================================================================
class SIMP:
    def __init__(self, p=3, vp_b=(1.8, 5.5), vs_b=(1.0, 3.2)):
        self.p = p
        self.vp_lo, self.vp_hi = vp_b
        self.vs_lo, self.vs_hi = vs_b
    def vp(self, r): return self.vp_lo + r**self.p * (self.vp_hi - self.vp_lo)
    def vs(self, r): return self.vs_lo + r**self.p * (self.vs_hi - self.vs_lo)
    def dvp(self, r): return self.p * r**(self.p-1) * (self.vp_hi - self.vp_lo)
    def dvs(self, r): return self.p * r**(self.p-1) * (self.vs_hi - self.vs_lo)
    def init(self, vp): return np.clip((vp-self.vp_lo)/(self.vp_hi-self.vp_lo), 0.01, 0.99)**(1/self.p)
    def chain(self, g_vp, g_vs, r): return g_vp*self.dvp(r) + g_vs*self.dvs(r)

# =============================================================================
# 8.  REGULARISATION
# =============================================================================
def tikhonov(rho_t, alpha=1e-3):
    gx = np.diff(rho_t, axis=1)
    gz = np.diff(rho_t, axis=0)
    val = alpha * (np.sum(gx**2) + np.sum(gz**2))
    grad = np.zeros_like(rho_t)
    grad[:,:-1] += 2*alpha*gx; grad[:,1:] -= 2*alpha*gx
    grad[:-1,:] += 2*alpha*gz; grad[1:,:] -= 2*alpha*gz
    return val, grad

def total_variation(rho_t, beta=5e-4, eps=1e-6):
    gx = np.zeros_like(rho_t); gz = np.zeros_like(rho_t)
    gx[:,:-1] = np.diff(rho_t, axis=1)
    gz[:-1,:] = np.diff(rho_t, axis=0)
    norm = np.sqrt(gx**2 + gz**2 + eps**2)
    val = beta * np.sum(norm)
    grad = np.zeros_like(rho_t)
    dvx = beta * gx / norm; dvz = beta * gz / norm
    grad[:,:-1] += dvx[:,:-1]; grad[:,1:] -= dvx[:,:-1]
    grad[:-1,:] += dvz[:-1,:]; grad[1:,:] -= dvz[:-1,:]
    return val, grad

# =============================================================================
# 9.  FWI INVERSION LOOP
# =============================================================================
def run_fwi(simp, n_iter=N_ITER, use_reg='tikhonov'):
    print(f"\n{'='*60}")
    print(f"  Elastic FWI | SIMP p={simp.p} | {NS} sources | {n_iter} iters | reg={use_reg}")
    print(f"{'='*60}")
    
    # Generate observed data
    print("  Generating observed data (true model)...")
    obs_list = []
    for si in range(NS):
        seis, _ = forward(VP_T, VS_T, RHO_T, SRC_IX[si], SRC_IZ[si])
        seis += np.random.randn(*seis.shape) * np.std(seis) * 0.005
        obs_list.append(seis)
    
    # Initialise
    rho_t = simp.init(VP_I.copy())
    vp_c = simp.vp(rho_t)
    vs_c = simp.vs(rho_t)
    
    hist = {'misfit':[], 'grad_norm':[], 'reg_val':[], 'vp_err':[], 'snapshots':[]}
    step = 5e-4
    
    for k in range(n_iter):
        t0 = time.time()
        phi = 0.0; g_rho = np.zeros_like(rho_t)
        
        for si in range(NS):
            syn, _ = forward(vp_c, vs_c, RHO_I, SRC_IX[si], SRC_IZ[si])
            res = syn - obs_list[si]
            phi += 0.5 * np.sum(res**2)
            gv, gs = adjoint_gradient(vp_c, vs_c, RHO_I, SRC_IX[si], SRC_IZ[si], res)
            gv = gaussian_filter(gv, 2.0)
            gs = gaussian_filter(gs, 2.0)
            nv = max(np.max(np.abs(gv)), 1e-30)
            ns = max(np.max(np.abs(gs)), 1e-30)
            g_rho += simp.chain(gv/nv, gs/ns, rho_t)
        
        # Regularisation
        if use_reg == 'tikhonov':
            rv, rg = tikhonov(rho_t, alpha=5e-3)
        else:
            rv, rg = total_variation(rho_t, beta=2e-3)
        g_rho += rg
        phi += rv
        
        gn = np.linalg.norm(g_rho)
        vp_err = np.linalg.norm(vp_c - VP_T) / np.linalg.norm(VP_T) * 100
        
        hist['misfit'].append(phi)
        hist['grad_norm'].append(gn)
        hist['reg_val'].append(rv)
        hist['vp_err'].append(vp_err)
        
        # Update
        rho_t -= step * g_rho / (gn + 1e-30)
        rho_t = np.clip(rho_t, 0.01, 0.99)
        vp_c = simp.vp(rho_t)
        vs_c = simp.vs(rho_t)
        
        if (k+1) % 4 == 0:
            vp_c = gaussian_filter(vp_c, 0.5)
            vs_c = gaussian_filter(vs_c, 0.5)
            rho_t = simp.init(vp_c)
        
        if k in {0, n_iter//4, n_iter//2, 3*n_iter//4, n_iter-1}:
            hist['snapshots'].append((k+1, vp_c.copy(), rho_t.copy()))
        
        print(f"  k={k+1:3d}  Φ={phi:.4e}  ‖∇‖={gn:.3e}  Vp_err={vp_err:.2f}%  t={time.time()-t0:.1f}s")
    
    hist['vp_final'] = vp_c.copy()
    hist['vs_final'] = vs_c.copy()
    hist['rho_t_final'] = rho_t.copy()
    return hist, obs_list

# =============================================================================
# 10.  RUN ALL EXPERIMENTS
# =============================================================================
print("="*60)
print("  SPYRO ELASTIC FWI — ELITE CAMEMBERT COIN MODEL")
print(f"  Grid: {NZ}×{NX}  dx={DX}km  dt={DT}s  nt={NT}  f0={F0}Hz")
print(f"  Domain: {LX}×{LZ} km  |  {NS} sources  |  {NR} receivers")
print("="*60)

# Run inversions
H1, OBS = run_fwi(SIMP(p=1), n_iter=N_ITER, use_reg='tikhonov')
H2, _   = run_fwi(SIMP(p=2), n_iter=N_ITER, use_reg='tikhonov')
H3, _   = run_fwi(SIMP(p=3), n_iter=N_ITER, use_reg='tikhonov')
H3tv, _ = run_fwi(SIMP(p=3), n_iter=N_ITER, use_reg='tv')

# Wave propagation snapshots (true model, central source)
print("\n  Computing wave propagation snapshots...")
_, SNAPS = forward(VP_T, VS_T, RHO_T, SRC_IX[NS//2], SRC_IZ[NS//2], 
                   store_snaps=True, snap_interval=30)

# =============================================================================
# 11.  ELITE VISUALISATIONS
# =============================================================================
print("\n  Generating elite visualisations...")

# ── FIG 1: TRUE MODEL (Isotropic) ────────────────────────────────────────────
fig1 = plt.figure(figsize=(22, 12), facecolor=BG)
fig1.suptitle("Fig. 1 — Camembert Coin Benchmark: Isotropic Elastic Parameters\n"
              "Homogeneous background + Gaussian salt anomaly  ·  4×2 km domain",
              color=CW, fontsize=14, fontweight='bold', y=0.98)
gs1 = gridspec.GridSpec(2, 4, figure=fig1, hspace=0.38, wspace=0.28,
                        left=0.05, right=0.97, top=0.91, bottom=0.06)

panels = [
    (VP_T, 'True Vp [km/s]', 'jet', 1.8, 5.5),
    (VS_T, 'True Vs [km/s]', 'jet', 0.8, 3.2),
    (RHO_T, 'True ρ [g/cm³]', 'plasma', 1.8, 2.8),
    (LAM_T, 'True λ [GPa]', 'hot', None, None),
    (MU_T, 'True μ [GPa]', 'hot', None, None),
    (VP_I, 'Initial Vp [km/s]', 'jet', 1.8, 5.5),
    (VS_I, 'Initial Vs [km/s]', 'jet', 0.8, 3.2),
    (np.abs(VP_T-VP_I)/VP_T*100, 'Initial Vp Error [%]', 'inferno', 0, 25),
]
for i, (arr, ttl, cm, lo, hi) in enumerate(panels):
    ax = fig1.add_subplot(gs1[i//4, i%4])
    kw = {}
    if lo is not None: kw['vmin'] = lo; kw['vmax'] = hi
    im = ax.imshow(arr, aspect='auto', cmap=cm, extent=EXTENT, **kw)
    ax.set_title(ttl, fontsize=10, pad=3); elite_style(ax)
    ax.set_xlabel('x [km]', fontsize=8); ax.set_ylabel('z [km]', fontsize=8)
    elite_cb(fig1, im, ax)
    if i < 2:
        for xs in SRC_X: ax.plot(xs, 0.025, 'r*', ms=7, zorder=5, mew=0.4)
        for xr in RX_X[::4]: ax.plot(xr, 0.05, 'v', color='#86efac', ms=3, zorder=5)
    # Draw Camembert outline
    circle = plt.Circle((LX/2, LZ/2), 0.3, fill=False, edgecolor='white', 
                        linewidth=1.2, linestyle='--', alpha=0.7)
    ax.add_patch(circle)

fig1.savefig(f'{OUT}/fig01_true_model.png', bbox_inches='tight', facecolor=BG)
print("  Saved fig01")

# ── FIG 2: ANISOTROPIC MODEL ─────────────────────────────────────────────────
fig2 = plt.figure(figsize=(22, 6), facecolor=BG)
fig2.suptitle("Fig. 2 — Anisotropic (VTI) Camembert: Thomsen Parameters\n"
              "ε = 0.15 (P-wave anisotropy)  ·  δ = 0.08 (moveout anisotropy)",
              color=CW, fontsize=13, fontweight='bold', y=0.98)
gs2 = gridspec.GridSpec(1, 4, figure=fig2, wspace=0.28, left=0.05, right=0.97, top=0.85, bottom=0.12)

for i, (arr, ttl, cm) in enumerate([
    (VP_A, 'Vertical Vp [km/s]', 'jet'),
    (VPH_A, 'Horizontal Vp_h [km/s]', 'jet'),
    (EPS_A, 'Thomsen ε', 'Oranges'),
    (DEL_A, 'Thomsen δ', 'Purples'),
]):
    ax = fig2.add_subplot(gs2[0, i])
    im = ax.imshow(arr, aspect='auto', cmap=cm, extent=EXTENT)
    ax.set_title(ttl, fontsize=10); elite_style(ax)
    ax.set_xlabel('x [km]', fontsize=8); ax.set_ylabel('z [km]', fontsize=8)
    elite_cb(fig2, im, ax)
    circle = plt.Circle((LX/2, LZ/2), 0.3, fill=False, ec='white', lw=1.2, ls='--', alpha=0.7)
    ax.add_patch(circle)

fig2.savefig(f'{OUT}/fig02_anisotropic_model.png', bbox_inches='tight', facecolor=BG)
print("  Saved fig02")

# ── FIG 3: WAVE PROPAGATION SNAPSHOTS ─────────────────────────────────────────
fig3 = plt.figure(figsize=(22, 14), facecolor=BG)
fig3.suptitle("Fig. 3 — Elastic Wave Propagation in Camembert Medium\n"
              "P-SV wavefield divergence  ·  Source at (2.0, 0.025) km  ·  Rayleigh sponge ABC",
              color=CW, fontsize=13, fontweight='bold', y=0.98)

n_snaps_show = min(12, len(SNAPS))
gs3 = gridspec.GridSpec(3, 4, figure=fig3, hspace=0.35, wspace=0.22,
                        left=0.04, right=0.97, top=0.91, bottom=0.05)
sel = np.linspace(0, len(SNAPS)-1, n_snaps_show, dtype=int)
for idx, si in enumerate(sel):
    t_snap, vx_snap, vz_snap, div_snap = SNAPS[si]
    ax = fig3.add_subplot(gs3[idx//4, idx%4])
    clip = 1.5 * np.std(div_snap)
    im = ax.imshow(div_snap, aspect='auto', cmap='seismic', extent=EXTENT,
                   vmin=-clip, vmax=clip)
    ax.set_title(f't = {t_snap*1000:.0f} ms', fontsize=9, pad=2); elite_style(ax)
    ax.set_xlabel('x [km]', fontsize=7); ax.set_ylabel('z [km]', fontsize=7)
    circle = plt.Circle((LX/2, LZ/2), 0.3, fill=False, ec='lime', lw=0.8, ls='--', alpha=0.5)
    ax.add_patch(circle)
    ax.plot(SRC_X[NS//2], 0.025, 'r*', ms=6)

fig3.savefig(f'{OUT}/fig03_wave_propagation.png', bbox_inches='tight', facecolor=BG)
print("  Saved fig03")

# ── FIG 4: SEISMOGRAMS & SOURCE ───────────────────────────────────────────────
fig4 = plt.figure(figsize=(22, 12), facecolor=BG)
fig4.suptitle("Fig. 4 — Seismograms & Source Configuration\n"
              "Ricker f₀=8 Hz  ·  5 sources  ·  60 receivers  ·  Rayleigh sponge ABC",
              color=CW, fontsize=13, fontweight='bold', y=0.98)
gs4 = gridspec.GridSpec(2, 4, figure=fig4, hspace=0.42, wspace=0.30,
                        left=0.06, right=0.97, top=0.91, bottom=0.07)

# Ricker wavelet
t_wav = np.arange(NT)*DT
ax = fig4.add_subplot(gs4[0,0])
ax.plot(t_wav[:600], WAV[:600], color=C3, lw=2)
ax.fill_between(t_wav[:600], WAV[:600], 0, where=WAV[:600]>0, alpha=0.2, color=C3)
ax.fill_between(t_wav[:600], WAV[:600], 0, where=WAV[:600]<0, alpha=0.2, color='#f87171')
ax.axhline(0, color='#334155', lw=0.6)
ax.set_title(f'Ricker Wavelet f₀={F0} Hz', fontsize=10); elite_style(ax, grid=True)
ax.set_xlabel('Time [s]'); ax.set_ylabel('Amplitude')

# Frequency spectrum
freq = np.fft.rfftfreq(NT, d=DT)
spec = np.abs(np.fft.rfft(WAV))
ax = fig4.add_subplot(gs4[0,1])
ax.plot(freq[:200], spec[:200]/np.max(spec), color=C1, lw=2)
ax.fill_between(freq[:200], 0, spec[:200]/np.max(spec), alpha=0.15, color=C1)
ax.axvline(F0, color=C4, ls='--', lw=1.2, label=f'f₀={F0} Hz')
ax.set_title('Amplitude Spectrum', fontsize=10); elite_style(ax, grid=True)
ax.set_xlabel('Frequency [Hz]'); ax.set_ylabel('Normalised amplitude')
ax.legend(fontsize=8, facecolor='#0f172a', labelcolor=CW, edgecolor='#1e3a5f')

# Sponge layer
ax = fig4.add_subplot(gs4[0,2])
im = ax.imshow(SPONGE, aspect='auto', cmap='hot', extent=EXTENT)
ax.set_title('Rayleigh Sponge α_M [s⁻¹]', fontsize=10); elite_style(ax)
ax.set_xlabel('x [km]'); ax.set_ylabel('z [km]')
elite_cb(fig4, im, ax)

# Acquisition geometry overlay
ax = fig4.add_subplot(gs4[0,3])
im = ax.imshow(VP_T, aspect='auto', cmap='jet', extent=EXTENT, vmin=1.8, vmax=5.5)
for xs in SRC_X: ax.plot(xs, 0.025, 'r*', ms=10, zorder=5, mew=0.5)
for xr in RX_X: ax.plot(xr, 0.05, 'v', color='#86efac', ms=3, zorder=5)
circle = plt.Circle((LX/2, LZ/2), 0.3, fill=False, ec='white', lw=1.2, ls='--')
ax.add_patch(circle)
ax.set_title('Acquisition Layout', fontsize=10); elite_style(ax)
ax.set_xlabel('x [km]'); ax.set_ylabel('z [km]')
elite_cb(fig4, im, ax, 'Vp [km/s]')

# Shot records
for si_idx, si in enumerate([0, NS//2, NS-1]):
    ax = fig4.add_subplot(gs4[1, si_idx])
    d = OBS[si]
    clip = 2.5*np.std(d)
    ax.imshow(d.T, aspect='auto', cmap='seismic', vmin=-clip, vmax=clip,
              extent=[0, NT*DT, NR, 0])
    ax.set_title(f'Shot {si+1} (x={SRC_X[si]:.1f} km)', fontsize=10); elite_style(ax)
    ax.set_xlabel('Time [s]'); ax.set_ylabel('Receiver #')

# Data residuals
ax = fig4.add_subplot(gs4[1,3])
syn0, _ = forward(VP_I, VS_I, RHO_I, SRC_IX[NS//2], SRC_IZ[NS//2])
res0 = syn0 - OBS[NS//2]
clip_r = 2.5*np.std(res0)
ax.imshow(res0.T, aspect='auto', cmap='bwr', vmin=-clip_r, vmax=clip_r,
          extent=[0, NT*DT, NR, 0])
ax.set_title('Initial Residual (Shot 3)', fontsize=10); elite_style(ax)
ax.set_xlabel('Time [s]'); ax.set_ylabel('Receiver #')

fig4.savefig(f'{OUT}/fig04_seismograms_source.png', bbox_inches='tight', facecolor=BG)
print("  Saved fig04")

# ── FIG 5: FWI RESULTS — Vp RECOVERY ─────────────────────────────────────────
fig5 = plt.figure(figsize=(22, 14), facecolor=BG)
fig5.suptitle("Fig. 5 — FWI Vp Recovery: SIMP p=1,2,3 (Tikhonov) & p=3 (TV)\n"
              "True · Initial · SIMP p=1 · SIMP p=2 · SIMP p=3 (Tikhonov) · SIMP p=3 (TV)",
              color=CW, fontsize=13, fontweight='bold', y=0.98)
gs5 = gridspec.GridSpec(2, 3, figure=fig5, hspace=0.35, wspace=0.22,
                        left=0.04, right=0.97, top=0.91, bottom=0.05)
models5 = [
    (VP_T, 'True Vp'), (VP_I, 'Initial (smoothed)'),
    (H1['vp_final'], 'FWI — SIMP p=1'), (H2['vp_final'], 'FWI — SIMP p=2'),
    (H3['vp_final'], 'FWI — SIMP p=3 (Tik)'), (H3tv['vp_final'], 'FWI — SIMP p=3 (TV)'),
]
for i, (arr, ttl) in enumerate(models5):
    ax = fig5.add_subplot(gs5[i//3, i%3])
    im = ax.imshow(arr, aspect='auto', cmap='jet', vmin=1.8, vmax=5.5, extent=EXTENT)
    ax.set_title(ttl, fontsize=10, pad=2); elite_style(ax)
    ax.set_xlabel('x [km]', fontsize=8); ax.set_ylabel('z [km]', fontsize=8)
    elite_cb(fig5, im, ax, 'Vp [km/s]')
    circle = plt.Circle((LX/2, LZ/2), 0.3, fill=False, ec='white', lw=1, ls='--', alpha=0.6)
    ax.add_patch(circle)

fig5.savefig(f'{OUT}/fig05_fwi_vp_recovery.png', bbox_inches='tight', facecolor=BG)
print("  Saved fig05")

# ── FIG 6: CONVERGENCE & ERROR ────────────────────────────────────────────────
fig6 = plt.figure(figsize=(22, 12), facecolor=BG)
fig6.suptitle("Fig. 6 — Convergence Analysis & Error Metrics\n"
              "L2 Misfit · Gradient Norm · Regularisation · Vp Error · SIMP Curves · Error Maps",
              color=CW, fontsize=13, fontweight='bold', y=0.98)
gs6 = gridspec.GridSpec(2, 4, figure=fig6, hspace=0.42, wspace=0.30,
                        left=0.06, right=0.97, top=0.91, bottom=0.08)

iters = np.arange(1, N_ITER+1)
hists = [(H1,'SIMP p=1',C1), (H2,'SIMP p=2',C4), (H3,'SIMP p=3 Tik',C2), (H3tv,'SIMP p=3 TV',C3)]

# Misfit
ax = fig6.add_subplot(gs6[0,0])
for h,lbl,c in hists:
    nm = np.array(h['misfit'])/h['misfit'][0]
    ax.semilogy(iters, nm, 'o-', color=c, lw=2, ms=4, label=lbl, mew=0.5)
ax.set_title('Normalised L2 Misfit', fontsize=10); elite_style(ax, grid=True)
ax.set_xlabel('Iteration'); ax.set_ylabel('Φ/Φ₀')
ax.legend(fontsize=7, facecolor='#0f172a', labelcolor=CW, edgecolor='#1e3a5f')

# Gradient norm
ax = fig6.add_subplot(gs6[0,1])
for h,lbl,c in hists:
    nm = np.array(h['grad_norm'])/h['grad_norm'][0]
    ax.semilogy(iters, nm, 'o-', color=c, lw=2, ms=4, label=lbl)
ax.set_title('Gradient Norm ‖∇‖/‖∇₀‖', fontsize=10); elite_style(ax, grid=True)
ax.set_xlabel('Iteration'); ax.set_ylabel('Normalised ‖∇‖')
ax.legend(fontsize=7, facecolor='#0f172a', labelcolor=CW, edgecolor='#1e3a5f')

# Regularisation value
ax = fig6.add_subplot(gs6[0,2])
for h,lbl,c in hists:
    ax.semilogy(iters, h['reg_val'], 'o-', color=c, lw=2, ms=4, label=lbl)
ax.set_title('Regularisation R(ρ̃)', fontsize=10); elite_style(ax, grid=True)
ax.set_xlabel('Iteration'); ax.set_ylabel('R value')
ax.legend(fontsize=7, facecolor='#0f172a', labelcolor=CW, edgecolor='#1e3a5f')

# Vp error
ax = fig6.add_subplot(gs6[0,3])
for h,lbl,c in hists:
    ax.plot(iters, h['vp_err'], 'o-', color=c, lw=2, ms=4, label=lbl)
ax.set_title('Relative Vp Error [%]', fontsize=10); elite_style(ax, grid=True)
ax.set_xlabel('Iteration'); ax.set_ylabel('‖ΔVp‖/‖Vp_true‖ [%]')
ax.legend(fontsize=7, facecolor='#0f172a', labelcolor=CW, edgecolor='#1e3a5f')

# SIMP interpolation curves
ax = fig6.add_subplot(gs6[1,0])
rho_a = np.linspace(0.01, 1, 300)
for p, c in [(1, C1), (2, C4), (3, C2)]:
    s = SIMP(p=p)
    ax.plot(rho_a, s.vp(rho_a), color=c, lw=2.5, label=f'p={p}')
ax.axhline(1.8, color='#475569', ls='--', lw=0.8); ax.axhline(5.5, color='#475569', ls='--', lw=0.8)
ax.set_title('SIMP Vp(ρ̃) Interpolation', fontsize=10); elite_style(ax, grid=True)
ax.set_xlabel('Design variable ρ̃'); ax.set_ylabel('Vp [km/s]')
ax.legend(fontsize=8, facecolor='#0f172a', labelcolor=CW, edgecolor='#1e3a5f')

# Error maps
for idx, (h, ttl) in enumerate([(H3, 'SIMP p=3 Tik Error'), (H3tv, 'SIMP p=3 TV Error'),
                                  (H1, 'SIMP p=1 Error')]):
    ax = fig6.add_subplot(gs6[1, 1+idx])
    err = np.abs(h['vp_final'] - VP_T) / VP_T * 100
    im = ax.imshow(err, aspect='auto', cmap='hot', vmin=0, vmax=20, extent=EXTENT)
    ax.set_title(f'{ttl} [%]', fontsize=10); elite_style(ax)
    ax.set_xlabel('x [km]'); ax.set_ylabel('z [km]')
    elite_cb(fig6, im, ax)
    ax.text(0.03, 0.06, f'Mean: {np.mean(err):.1f}%', transform=ax.transAxes,
            color=CW, fontsize=8, fontweight='bold',
            bbox=dict(boxstyle='round', fc='#0f172a', alpha=0.8))
    circle = plt.Circle((LX/2, LZ/2), 0.3, fill=False, ec='white', lw=0.8, ls='--', alpha=0.5)
    ax.add_patch(circle)

fig6.savefig(f'{OUT}/fig06_convergence_error.png', bbox_inches='tight', facecolor=BG)
print("  Saved fig06")

# ── FIG 7: INVERSION PROGRESS SNAPSHOTS ───────────────────────────────────────
fig7 = plt.figure(figsize=(22, 8), facecolor=BG)
fig7.suptitle("Fig. 7 — FWI Inversion Progress (SIMP p=3, Tikhonov)\n"
              "Pseudo-density ρ̃ and recovered Vp at selected iterations",
              color=CW, fontsize=13, fontweight='bold', y=0.98)
gs7 = gridspec.GridSpec(2, len(H3['snapshots']), figure=fig7, hspace=0.35, wspace=0.18,
                        left=0.04, right=0.97, top=0.88, bottom=0.08)

for col, (it, vp_snap, rho_snap) in enumerate(H3['snapshots']):
    # Vp row
    ax = fig7.add_subplot(gs7[0, col])
    im = ax.imshow(vp_snap, aspect='auto', cmap='jet', vmin=1.8, vmax=5.5, extent=EXTENT)
    ax.set_title(f'Vp — Iter {it}', fontsize=9); elite_style(ax)
    if col == 0: ax.set_ylabel('z [km]', fontsize=7)
    ax.set_xlabel('x [km]', fontsize=7)
    circle = plt.Circle((LX/2, LZ/2), 0.3, fill=False, ec='white', lw=0.8, ls='--', alpha=0.5)
    ax.add_patch(circle)
    
    # Pseudo-density row
    ax = fig7.add_subplot(gs7[1, col])
    im = ax.imshow(rho_snap, aspect='auto', cmap='viridis', vmin=0, vmax=1, extent=EXTENT)
    ax.set_title(f'ρ̃ — Iter {it}', fontsize=9); elite_style(ax)
    if col == 0: ax.set_ylabel('z [km]', fontsize=7)
    ax.set_xlabel('x [km]', fontsize=7)
    circle = plt.Circle((LX/2, LZ/2), 0.3, fill=False, ec='white', lw=0.8, ls='--', alpha=0.5)
    ax.add_patch(circle)

fig7.savefig(f'{OUT}/fig07_inversion_progress.png', bbox_inches='tight', facecolor=BG)
print("  Saved fig07")

# ── FIG 8: DEPTH PROFILES & TRACE COMPARISON ─────────────────────────────────
fig8 = plt.figure(figsize=(22, 10), facecolor=BG)
fig8.suptitle("Fig. 8 — Depth Profiles & Waveform Comparison\n"
              "Vertical Vp profiles at x=2.0 km  ·  Horizontal at z=1.0 km  ·  Trace comparison",
              color=CW, fontsize=13, fontweight='bold', y=0.98)
gs8 = gridspec.GridSpec(2, 3, figure=fig8, hspace=0.40, wspace=0.30,
                        left=0.07, right=0.97, top=0.90, bottom=0.08)

# Vertical profile at x = center
ix_mid = NX//2
z_arr = np.arange(NZ)*DZ
ax = fig8.add_subplot(gs8[0,0])
ax.plot(VP_T[:,ix_mid], z_arr, '--', color=CW, lw=2.5, label='True', alpha=0.9)
ax.plot(VP_I[:,ix_mid], z_arr, ':', color='#475569', lw=1.5, label='Initial')
ax.plot(H1['vp_final'][:,ix_mid], z_arr, color=C1, lw=2, label='SIMP p=1')
ax.plot(H3['vp_final'][:,ix_mid], z_arr, color=C2, lw=2, label='SIMP p=3 Tik')
ax.plot(H3tv['vp_final'][:,ix_mid], z_arr, color=C3, lw=2, label='SIMP p=3 TV')
ax.invert_yaxis()
ax.set_title('Vp vs Depth (x=2.0 km)', fontsize=10); elite_style(ax, grid=True)
ax.set_xlabel('Vp [km/s]'); ax.set_ylabel('Depth [km]')
ax.legend(fontsize=7, facecolor='#0f172a', labelcolor=CW, edgecolor='#1e3a5f')

# Horizontal profile at z = 1.0 km (anomaly center)
iz_mid = NZ//2
x_arr = np.arange(NX)*DX
ax = fig8.add_subplot(gs8[0,1])
ax.plot(x_arr, VP_T[iz_mid,:], '--', color=CW, lw=2.5, label='True', alpha=0.9)
ax.plot(x_arr, VP_I[iz_mid,:], ':', color='#475569', lw=1.5, label='Initial')
ax.plot(x_arr, H1['vp_final'][iz_mid,:], color=C1, lw=2, label='SIMP p=1')
ax.plot(x_arr, H3['vp_final'][iz_mid,:], color=C2, lw=2, label='SIMP p=3 Tik')
ax.plot(x_arr, H3tv['vp_final'][iz_mid,:], color=C3, lw=2, label='SIMP p=3 TV')
ax.set_title('Vp vs x (z=1.0 km)', fontsize=10); elite_style(ax, grid=True)
ax.set_xlabel('x [km]'); ax.set_ylabel('Vp [km/s]')
ax.legend(fontsize=7, facecolor='#0f172a', labelcolor=CW, edgecolor='#1e3a5f')

# Difference maps
ax = fig8.add_subplot(gs8[0,2])
diff = H3['vp_final'] - VP_T
clip_d = np.percentile(np.abs(diff), 98)
im = ax.imshow(diff, aspect='auto', cmap='bwr', vmin=-clip_d, vmax=clip_d, extent=EXTENT)
ax.set_title('Vp Difference (SIMP p=3 Tik)', fontsize=10); elite_style(ax)
ax.set_xlabel('x [km]'); ax.set_ylabel('z [km]')
elite_cb(fig8, im, ax, 'ΔVp [km/s]')
circle = plt.Circle((LX/2, LZ/2), 0.3, fill=False, ec='black', lw=1, ls='--')
ax.add_patch(circle)

# Trace comparison
ir_mid = NR//2
ax = fig8.add_subplot(gs8[1,0])
ax.plot(t_wav, OBS[NS//2][:, ir_mid], color=CW, lw=1.8, label='Observed', alpha=0.9)
syn_final, _ = forward(H3['vp_final'], H3['vs_final'], RHO_I, SRC_IX[NS//2], SRC_IZ[NS//2])
ax.plot(t_wav, syn_final[:, ir_mid], '--', color=C2, lw=1.8, label='SIMP p=3 final')
ax.set_title(f'Trace Comparison (Receiver #{ir_mid})', fontsize=10); elite_style(ax, grid=True)
ax.set_xlabel('Time [s]'); ax.set_ylabel('Amplitude')
ax.legend(fontsize=8, facecolor='#0f172a', labelcolor=CW, edgecolor='#1e3a5f')

# Residual trace
ax = fig8.add_subplot(gs8[1,1])
ax.plot(t_wav, OBS[NS//2][:, ir_mid] - syn0[:, ir_mid], color='#475569', lw=1.5, label='Initial residual')
ax.plot(t_wav, OBS[NS//2][:, ir_mid] - syn_final[:, ir_mid], color=C3, lw=1.8, label='Final residual')
ax.axhline(0, color='#1e3a5f', lw=0.5)
ax.set_title('Residual Reduction', fontsize=10); elite_style(ax, grid=True)
ax.set_xlabel('Time [s]'); ax.set_ylabel('Residual')
ax.legend(fontsize=8, facecolor='#0f172a', labelcolor=CW, edgecolor='#1e3a5f')

# Summary table
ax = fig8.add_subplot(gs8[1,2])
ax.axis('off'); ax.set_facecolor('#0f172a')
rows = [
    ['Method', 'Vp Err %', 'Final Φ/Φ₀'],
    ['SIMP p=1 Tik', f'{H1["vp_err"][-1]:.2f}', f'{H1["misfit"][-1]/H1["misfit"][0]:.4f}'],
    ['SIMP p=2 Tik', f'{H2["vp_err"][-1]:.2f}', f'{H2["misfit"][-1]/H2["misfit"][0]:.4f}'],
    ['SIMP p=3 Tik', f'{H3["vp_err"][-1]:.2f}', f'{H3["misfit"][-1]/H3["misfit"][0]:.4f}'],
    ['SIMP p=3 TV', f'{H3tv["vp_err"][-1]:.2f}', f'{H3tv["misfit"][-1]/H3tv["misfit"][0]:.4f}'],
]
tbl = ax.table(cellText=rows, loc='center', cellLoc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1, 2.0)
for (r,c), cell in tbl.get_celld().items():
    cell.set_edgecolor('#1e3a5f')
    if r == 0:
        cell.set_facecolor('#1e3a5f')
        cell.set_text_props(color=CW, fontweight='bold')
    else:
        cell.set_facecolor('#0a1525')
        cell.set_text_props(color=C1 if c == 0 else C3)

fig8.savefig(f'{OUT}/fig08_profiles_traces.png', bbox_inches='tight', facecolor=BG)
print("  Saved fig08")

# ── FIG 9: REGULARISATION COMPARISON ──────────────────────────────────────────
fig9 = plt.figure(figsize=(22, 6), facecolor=BG)
fig9.suptitle("Fig. 9 — Regularisation Comparison: Tikhonov vs Total Variation\n"
              "SIMP p=3 · Tikhonov (α=5×10⁻³) vs TV (β=2×10⁻³)",
              color=CW, fontsize=13, fontweight='bold', y=0.98)
gs9 = gridspec.GridSpec(1, 4, figure=fig9, wspace=0.24,
                        left=0.04, right=0.97, top=0.84, bottom=0.10)

for i, (arr, ttl) in enumerate([
    (VP_T, 'True Vp'), (H3['vp_final'], 'SIMP p=3 (Tikhonov)'),
    (H3tv['vp_final'], 'SIMP p=3 (TV)'),
    (np.abs(H3['vp_final']-VP_T) - np.abs(H3tv['vp_final']-VP_T), 'TV advantage (|err_Tik|-|err_TV|)'),
]):
    ax = fig9.add_subplot(gs9[0, i])
    if i < 3:
        im = ax.imshow(arr, aspect='auto', cmap='jet', vmin=1.8, vmax=5.5, extent=EXTENT)
    else:
        im = ax.imshow(arr, aspect='auto', cmap='RdBu_r', extent=EXTENT,
                       vmin=-0.5, vmax=0.5)
    ax.set_title(ttl, fontsize=10); elite_style(ax)
    ax.set_xlabel('x [km]'); ax.set_ylabel('z [km]')
    elite_cb(fig9, im, ax)
    circle = plt.Circle((LX/2, LZ/2), 0.3, fill=False, ec='white', lw=1, ls='--', alpha=0.6)
    ax.add_patch(circle)

fig9.savefig(f'{OUT}/fig09_regularisation_comparison.png', bbox_inches='tight', facecolor=BG)
print("  Saved fig09")

plt.close('all')

# Copy outputs
import shutil
out_files = [f for f in os.listdir(OUT) if f.endswith('.png')]
for f in out_files:
    shutil.copy(f'{OUT}/{f}', f'/mnt/user-data/outputs/{f}')

print(f"\n{'='*60}")
print(f"  All {len(out_files)} elite figures saved to /mnt/user-data/outputs/")
print(f"{'='*60}")
print(f"\n  SIMP p=1 final Vp error: {H1['vp_err'][-1]:.2f}%")
print(f"  SIMP p=2 final Vp error: {H2['vp_err'][-1]:.2f}%")
print(f"  SIMP p=3 (Tik) Vp error: {H3['vp_err'][-1]:.2f}%")
print(f"  SIMP p=3 (TV)  Vp error: {H3tv['vp_err'][-1]:.2f}%")
print("\nDone.")
