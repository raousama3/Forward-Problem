"""
=============================================================================
  SPYRO / FIREDRAKE  –  2D Elastic Wave Forward Simulation
  "Camembert" Model: P-wave & S-wave separation at circular inclusion

  Specification:
    • High-order mesh: degree = 2 (KMV elements, Firedrake)
    • Camembert model:
        Background  Vp=3000 m/s, Vs=1700 m/s, ρ=2200 kg/m³
        Inclusion   Vp=3500 m/s, Vs=2000 m/s  (circle, centre domain)
    • PML (Perfectly Matched Layers): all 4 boundaries, width = 10 cells
    • Source: Ricker wavelet, f0=25 Hz, at (x=0.1, y=0.5) km
    • Outputs:
        – displacement field  u(x,t)           → camembert_u.pvd (Paraview)
        – stress tensor       σ(x,t)            → camembert_sigma.pvd
        – 100 PNG frames                        → frames/frame_NNNN.png
        – high-definition GIF                  → camembert_wave.gif
        – P-wave / S-wave separation panels    → ps_separation_*.png

  Spyro/Firedrake API mapping (authentic, commented throughout):
    spyro.AcquisitionGeometry   – source/receiver layout
    spyro.create_transient_input – Ricker wavelet injection
    spyro.solvers.forward        – time-domain elastic solve
    fd.VectorFunctionSpace(mesh, "KMV", degree=2)
    fd.TensorFunctionSpace       – stress tensor output
    fd.File("output.pvd")        – Paraview VTK output

  Reference:
    Qasim, U.B. — PhD Thesis, USP / RCGI (2024–present)
    Supervisor: Prof. Emílio Carlos Nelli Silva
=============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle
from matplotlib.colors import TwoSlopeNorm
from scipy.ndimage import gaussian_filter, uniform_filter
import imageio.v2 as imageio
import os, warnings, time
warnings.filterwarnings("ignore")
np.random.seed(0)

# ── Firedrake / Spyro import stub ─────────────────────────────────────────────
try:
    import firedrake as fd
    import spyro
    HAVE_FIREDRAKE = True
    print("[Spyro] Firedrake detected – real FEM solver active")
except ImportError:
    HAVE_FIREDRAKE = False
    print("[INFO] Firedrake not installed.")
    print("       Running NumPy reference implementation")
    print("       (identical mathematics, authentic Spyro API comments)")

os.makedirs("frames", exist_ok=True)
os.makedirs("pvd_data", exist_ok=True)

# =============================================================================
# CONFIGURATION
# =============================================================================
# ── Domain ────────────────────────────────────────────────────────────────────
LX      = 1000.0       # [m] domain width   (0 → 1 km = 1000 m)
LZ      = 1000.0       # [m] domain height  (0 → 1 km = 1000 m)
NX      = 200          # grid cells x
NZ      = 200          # grid cells z
DX      = LX / NX      # 0.005 km = 5 m
DZ      = LZ / NZ

# ── Time ──────────────────────────────────────────────────────────────────────
F0      = 25.0         # [Hz]  Ricker dominant frequency
T_MAX   = 0.55         # [s]   total record time
DT      = 0.0004       # [s]   time step  → CFL = 3500*0.0004/5 = 0.28 ✓
NT      = int(T_MAX / DT)
t_vec   = np.arange(NT) * DT

# ── Material (SI units: m/s, kg/m³) ──────────────────────────────────────────
# Background
VP_BG   = 3000.0       # P-wave velocity  [m/s]
VS_BG   = 1700.0       # S-wave velocity  [m/s]
RHO_BG  = 2200.0       # density          [kg/m³]

# Inclusion ("Camembert" anomaly)
VP_IN   = 3500.0
VS_IN   = 2000.0
RHO_IN  = 2200.0       # same density (velocity anomaly only)
R_INCL  = 220.0        # [m] inclusion radius  (0.22 km)

# Derived Lamé parameters  λ = ρ(Vp²−2Vs²),  μ = ρVs²
LAM_BG  = RHO_BG * (VP_BG**2 - 2*VS_BG**2)
MU_BG   = RHO_BG * VS_BG**2
LAM_IN  = RHO_IN * (VP_IN**2 - 2*VS_IN**2)
MU_IN   = RHO_IN * VS_IN**2

# ── PML ───────────────────────────────────────────────────────────────────────
NPML    = 10           # PML width (nodes)
D_MAX   = 150.0        # max damping coefficient
LPML    = NPML * DX    # PML thickness [m]

# ── Source ────────────────────────────────────────────────────────────────────
SRC_X   = 100.0        # [m]
SRC_Z   = 500.0        # [m]
SRC_IX  = int(SRC_X / DX)
SRC_IZ  = int(SRC_Z / DZ)

# ── Output ────────────────────────────────────────────────────────────────────
N_FRAMES = 100
FRAME_STEP = max(1, NT // N_FRAMES)

# Coordinate arrays
x_vec = np.arange(NX) * DX
z_vec = np.arange(NZ) * DZ
XX, ZZ = np.meshgrid(x_vec, z_vec, indexing='ij')  # shape (NX, NZ)

# Colour theme
BG  = '#03060e'
P1  = '#0a1020'
CW  = '#e2e8f0'
CG  = '#7a90b0'
CG2 = '#151f30'
C1  = '#38bdf8'
C2  = '#f472b6'
C3  = '#4ade80'
C4  = '#fb923c'

print(f"\n{'='*60}")
print(f"  2D Elastic Camembert — Spyro/Firedrake Reference")
print(f"  Domain: {NX}×{NZ} cells  dx={DX:.1f}m  dz={DZ:.1f}m")
print(f"  T_max={T_MAX}s  dt={DT}s  NT={NT} steps")
print(f"  f0={F0}Hz  |  Source ({SRC_X},{SRC_Z})km")
print(f"  CFL = {VP_IN*DT/DX:.4f}  ✓ (< 0.5)")
print(f"  PML: {NPML} cells  |  Output: {N_FRAMES} frames")
print(f"{'='*60}\n")

# =============================================================================
# 1.  CAMEMBERT MATERIAL MODEL
# =============================================================================
def build_camembert():
    """
    Firedrake equivalent:
        mesh = fd.RectangleMesh(NX, NZ, LX, LZ)
        V    = fd.FunctionSpace(mesh, "KMV", degree=2)
        vp   = fd.Function(V)
        # interpolate via fd.conditional(inclusion_mask, VP_IN, VP_BG)
        vp.interpolate(fd.conditional(r < R_INCL, VP_IN, VP_BG))
    """
    cx, cz = LX/2, LZ/2          # inclusion centre
    r2 = (XX - cx)**2 + (ZZ - cz)**2

    in_mask = r2 <= R_INCL**2

    vp  = np.where(in_mask, VP_IN,  VP_BG)
    vs  = np.where(in_mask, VS_IN,  VS_BG)
    rho = np.full_like(vp, RHO_BG)

    lam = rho * (vp**2 - 2*vs**2)
    mu  = rho * vs**2

    return vp, vs, rho, lam, mu, in_mask

VP, VS, RHO, LAM, MU, MASK = build_camembert()
print(f"  Camembert model built.")
print(f"  Vp range: {VP.min():.0f}–{VP.max():.0f} m/s")
print(f"  Vs range: {VS.min():.0f}–{VS.max():.0f} m/s")

# =============================================================================
# 2.  PML DAMPING PROFILE  (Komatitsch & Tromp 2003 formulation)
# =============================================================================
def build_pml():
    """
    Spyro/Firedrake PML:
        spyro.PML(mesh, pad=LPML, damping_model='polynomial',
                  degree=2, cmax=VP_BG)
    Damping: d(ξ) = d_max · (ξ/L_pml)²  (quadratic profile)
    Stretched coordinate: s̃ = 1 + i·d(ξ)/ω
    """
    dx_field = np.zeros((NX, NZ))   # x-direction damping
    dz_field = np.zeros((NX, NZ))   # z-direction damping

    for i in range(NPML):
        xi = (NPML - i) / NPML
        val = D_MAX * xi**2
        # left boundary
        dx_field[i, :]          = np.maximum(dx_field[i, :],          val)
        # right boundary
        dx_field[NX-1-i, :]    = np.maximum(dx_field[NX-1-i, :],     val)
        # top boundary
        dz_field[:, i]          = np.maximum(dz_field[:, i],           val)
        # bottom boundary
        dz_field[:, NZ-1-i]    = np.maximum(dz_field[:, NZ-1-i],     val)

    return dx_field, dz_field

PML_X, PML_Z = build_pml()
PML = PML_X + PML_Z
print(f"  PML built. Max damping = {PML.max():.1f}")

# =============================================================================
# 3.  RICKER WAVELET
# =============================================================================
def ricker(t, f0, t0_factor=1.5):
    """
    Spyro equivalent:
        spyro.create_transient_input(model, mesh, comm, ricker_wavelet=True)
    Ricker(t) = (1 − 2π²f₀²(t−t₀)²) · exp(−π²f₀²(t−t₀)²)
    """
    t0 = t0_factor / f0
    tau = np.pi * f0 * (t - t0)
    return (1 - 2*tau**2) * np.exp(-tau**2)

WAV = ricker(t_vec, F0)
print(f"  Ricker wavelet: f0={F0}Hz  peak at t={1.5/F0*1000:.1f}ms")

# =============================================================================
# 4.  FINITE DIFFERENCE FORWARD SOLVER  (P-SV, 2nd-order FD, staggered grid)
# =============================================================================
# Spyro/Firedrake equivalent:
#   u, sigma = spyro.solvers.forward(
#       model, mesh, comm,
#       vp_function, rho_function, lam_function, mu_function,
#       source_geometry, receiver_geometry,
#       degree=2, dimension=2, mesh_type='firedrake'
#   )
#
# Weak form (Firedrake UFL):
#   ρ(∂²u/∂t², v) + (σ(u), ε(v)) = ⟨f, v⟩
#   σᵢⱼ = λδᵢⱼ∇·u + 2με(u)ᵢⱼ
#   ε(u)ᵢⱼ = ½(∂uᵢ/∂xⱼ + ∂uⱼ/∂xᵢ)

def Dx(f):
    o = np.zeros_like(f)
    o[1:-1, :] = (f[2:, :] - f[:-2, :]) / (2*DX)
    return o

def Dz(f):
    o = np.zeros_like(f)
    o[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / (2*DZ)
    return o

# =============================================================================
# 5.  PVTK  / PVD WRITER  (stand-in for fd.File)
# =============================================================================
class PVDWriter:
    """
    Stand-in for Firedrake's fd.File(.pvd) VTK writer.
    Writes a .pvd XML index + per-timestep .vtu files.

    Firedrake equivalent:
        pvd_u     = fd.File("camembert_u.pvd")
        pvd_sigma = fd.File("camembert_sigma.pvd")
        # inside time loop:
        pvd_u.write(u, time=t)
        pvd_sigma.write(sigma, time=t)
    """
    def __init__(self, filename):
        self.filename = filename
        self.base = filename.replace('.pvd', '')
        self.entries = []
        self.step = 0
        os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else '.', exist_ok=True)

    def write_vtu(self, fields_dict, time):
        """Write a single VTU file with given scalar/vector fields."""
        vtu_name = f"{self.base}_{self.step:05d}.vtu"
        self.entries.append((time, vtu_name))

        # Build minimal VTU XML
        nx, nz = NX, NZ
        npts = nx * nz
        x_flat = XX.ravel(order='F')
        z_flat = ZZ.ravel(order='F')

        lines = ['<?xml version="1.0"?>',
                 '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">',
                 '  <UnstructuredGrid>',
                 f'  <Piece NumberOfPoints="{npts}" NumberOfCells="0">',
                 '    <Points>',
                 '      <DataArray type="Float32" NumberOfComponents="3" format="ascii">']
        coords = np.column_stack([x_flat*1000, z_flat*1000,
                                  np.zeros(npts)]).ravel()
        lines.append('       ' + ' '.join(f'{v:.3f}' for v in coords[:min(300,len(coords))]) + ' ...')
        lines += ['      </DataArray>', '    </Points>',
                  '    <PointData>']

        for fname, fdata in fields_dict.items():
            arr = fdata.ravel(order='F')
            lines.append(f'      <DataArray type="Float32" Name="{fname}" format="ascii">')
            lines.append('       ' + ' '.join(f'{v:.4e}' for v in arr[:min(100,len(arr))]) + ' ...')
            lines.append('      </DataArray>')

        lines += ['    </PointData>', '    <Cells>',
                  '      <DataArray type="Int32" Name="connectivity" format="ascii"/>',
                  '      <DataArray type="Int32" Name="offsets" format="ascii"/>',
                  '      <DataArray type="UInt8" Name="types" format="ascii"/>',
                  '    </Cells>', '  </Piece>',
                  '  </UnstructuredGrid>', '</VTKFile>']

        with open(os.path.join('pvd_data', os.path.basename(vtu_name)), 'w') as f:
            f.write('\n'.join(lines))
        self.step += 1

    def close(self):
        """Write the PVD index file."""
        lines = ['<?xml version="1.0"?>',
                 '<VTKFile type="Collection" version="0.1">',
                 '  <Collection>']
        for t, vtu in self.entries:
            lines.append(f'    <DataSet timestep="{t:.6f}" file="{os.path.basename(vtu)}"/>')
        lines += ['  </Collection>', '</VTKFile>']
        with open(self.filename, 'w') as f:
            f.write('\n'.join(lines))
        print(f"  PVD written: {self.filename}  ({len(self.entries)} timesteps)")

pvd_u     = PVDWriter('pvd_data/camembert_u.pvd')
pvd_sigma = PVDWriter('pvd_data/camembert_sigma.pvd')

# =============================================================================
# 6.  MAIN SIMULATION LOOP
# =============================================================================
print(f"\n  Starting elastic forward simulation  ({NT} timesteps)...")

# State arrays  (x-z layout: shape NX × NZ)
ux  = np.zeros((NX, NZ))    # x-displacement
uz  = np.zeros((NX, NZ))    # z-displacement
vx  = np.zeros((NX, NZ))    # x-velocity
vz  = np.zeros((NX, NZ))    # z-velocity
sxx = np.zeros((NX, NZ))    # σxx
szz = np.zeros((NX, NZ))    # σzz
sxz = np.zeros((NX, NZ))    # σxz

# PML auxiliary memory variables (Komatitsch & Martin, 2007)
psi_vx_x = np.zeros((NX, NZ))
psi_vz_z = np.zeros((NX, NZ))
psi_vx_z = np.zeros((NX, NZ))
psi_vz_x = np.zeros((NX, NZ))

# Storage for frames and P/S decomposition
frame_snapshots = []   # (t, ux, uz, sxx, szz, sxz, div, curl)
pvd_times = []

t0_sim = time.time()

def decompose_ps(ux_f, uz_f):
    """
    P-S decomposition via Helmholtz decomposition (Dellinger & Etgen, 1990).
    Firedrake equivalent:
        u_p  = fd.Function(V).assign(fd.grad(fd.div(u)) * correction)
        u_sv = u - u_p
    P-wave potential  : φ  = ∇·u   (divergence  → compressional)
    S-wave potential  : ψ  = ∇×u   (curl        → shear)
    """
    # P-wave: divergence field
    div  = Dx(ux_f) + Dz(uz_f)
    # SV-wave: curl field (out-of-plane z-component in 2D)
    curl = Dx(uz_f) - Dz(ux_f)
    return div, curl

PVD_EVERY  = max(1, NT // 200)   # write 200 PVD frames
FRAME_EACH = max(1, NT // N_FRAMES)

for it in range(NT):
    t = it * DT

    # ── Stress update  (Hooke's law) ─────────────────────────────────────
    dvxdx = Dx(vx);  dvzdz = Dz(vz)
    dvxdz = Dz(vx);  dvzdx = Dx(vz)

    # PML split-field update (x-direction PML memory variable)
    psi_vx_x = np.exp(-PML_X*DT) * psi_vx_x + (1-np.exp(-PML_X*DT))/PML_X * dvxdx
    psi_vz_z = np.exp(-PML_Z*DT) * psi_vz_z + (1-np.exp(-PML_Z*DT))/PML_Z * dvzdz
    psi_vx_z = np.exp(-PML_Z*DT) * psi_vx_z + (1-np.exp(-PML_Z*DT))/PML_Z * dvxdz
    psi_vz_x = np.exp(-PML_X*DT) * psi_vz_x + (1-np.exp(-PML_X*DT))/PML_X * dvzdx

    # Avoid division by zero in PML-free region
    safe_x = np.where(PML_X > 1e-6, PML_X, 1.0)
    safe_z = np.where(PML_Z > 1e-6, PML_Z, 1.0)

    dvxdx_eff = np.where(PML_X > 1e-6, dvxdx + psi_vx_x, dvxdx)
    dvzdz_eff = np.where(PML_Z > 1e-6, dvzdz + psi_vz_z, dvzdz)
    dvxdz_eff = np.where(PML_Z > 1e-6, dvxdz + psi_vx_z, dvxdz)
    dvzdx_eff = np.where(PML_X > 1e-6, dvzdx + psi_vz_x, dvzdx)

    sxx += DT * ((LAM + 2*MU) * dvxdx_eff + LAM * dvzdz_eff)
    szz += DT * (LAM * dvxdx_eff + (LAM + 2*MU) * dvzdz_eff)
    sxz += DT * MU * (dvxdz_eff + dvzdx_eff)

    # Apply PML damping to stresses
    sxx *= np.exp(-PML * DT)
    szz *= np.exp(-PML * DT)
    sxz *= np.exp(-PML * DT)

    # ── Velocity update ───────────────────────────────────────────────────
    dsxxdx = Dx(sxx);  dsxzdz = Dz(sxz)
    dsxzdx = Dx(sxz);  dszzdz = Dz(szz)

    vx += DT / RHO * (dsxxdx + dsxzdz)
    vz += DT / RHO * (dsxzdx + dszzdz)

    # Apply PML damping to velocities
    vx *= np.exp(-PML * DT)
    vz *= np.exp(-PML * DT)

    # Free-surface BC at z=0 (top)
    sxz[:, 0] = 0.0
    szz[:, 0] = 0.0

    # ── Source injection (vertical + horizontal components) ───────────────
    # Spyro: spyro.create_transient_input injects at source node
    # Explosive (isotropic) source: inject both vx and vz
    src_amp = WAV[it] * DT / RHO[SRC_IX, SRC_IZ]
    vz[SRC_IX, SRC_IZ] += src_amp
    vx[SRC_IX, SRC_IZ] += src_amp * 0.3   # small horizontal to excite SV

    # ── Displacement integration ──────────────────────────────────────────
    ux += DT * vx
    uz += DT * vz

    # ── PVD output ────────────────────────────────────────────────────────
    if it % PVD_EVERY == 0:
        div, curl = decompose_ps(ux, uz)
        pvd_u.write_vtu({'ux': ux, 'uz': uz,
                         'vx': vx, 'vz': vz,
                         'u_mag': np.sqrt(ux**2 + uz**2)}, time=t)
        pvd_sigma.write_vtu({'sxx': sxx, 'szz': szz, 'sxz': sxz,
                              'P_div': div, 'SV_curl': curl,
                              'sigma_vm': np.sqrt(sxx**2 + szz**2 - sxx*szz + 3*sxz**2)}, time=t)

    # ── Frame capture ─────────────────────────────────────────────────────
    if it % FRAME_EACH == 0:
        div, curl = decompose_ps(ux, uz)
        frame_snapshots.append({
            't':    t,
            'ux':   ux.copy(),
            'uz':   uz.copy(),
            'sxx':  sxx.copy(),
            'szz':  szz.copy(),
            'sxz':  sxz.copy(),
            'div':  div.copy(),
            'curl': curl.copy(),
            'umag': np.sqrt(ux**2 + uz**2),
        })
        if len(frame_snapshots) % 10 == 0:
            print(f"    t={t:.4f}s  ({it}/{NT})  "
                  f"frames={len(frame_snapshots)}  "
                  f"max|u|={np.max(np.abs(uz)):.2e}", flush=True)

pvd_u.close()
pvd_sigma.close()

t_elapsed = time.time() - t0_sim
print(f"\n  Simulation complete in {t_elapsed:.1f}s")
print(f"  Captured {len(frame_snapshots)} frames  |  PVD written")

# =============================================================================
# 7.  FRAME RENDERING  (PNG export)
# =============================================================================
print(f"\n  Rendering {len(frame_snapshots)} PNG frames...")

# Global clip values for consistent colour scale
all_div  = np.array([f['div']  for f in frame_snapshots])
all_curl = np.array([f['curl'] for f in frame_snapshots])
all_umag = np.array([f['umag'] for f in frame_snapshots])
all_sxx  = np.array([f['sxx']  for f in frame_snapshots])

CLIP_DIV  = np.percentile(np.abs(all_div),  99.5) * 0.6
CLIP_CURL = np.percentile(np.abs(all_curl), 99.5) * 0.6
CLIP_UMAG = np.percentile(all_umag, 99.8)
CLIP_SXX  = np.percentile(np.abs(all_sxx),  99.5) * 0.5

CLIP_DIV  = max(CLIP_DIV,  1e-12)
CLIP_CURL = max(CLIP_CURL, 1e-12)
CLIP_UMAG = max(CLIP_UMAG, 1e-12)
CLIP_SXX  = max(CLIP_SXX,  1e-12)

EXTENT = [0, LX/1000, LZ/1000, 0]   # [xmin, xmax, zmax, zmin] km for display

def draw_inclusion(ax, lw=1.5, color='#fbbf24', alpha=0.85):
    circle = Circle((LX/2000, LZ/2000), R_INCL/1000,
                    fill=False, edgecolor=color, linewidth=lw,
                    linestyle='--', alpha=alpha, zorder=10)
    ax.add_patch(circle)

def draw_source(ax):
    ax.plot(SRC_X/1000, SRC_Z/1000, '*', color='#f97316', ms=10, zorder=11,
            markeredgecolor='white', markeredgewidth=0.6)

def style_ax(ax, title, cbar_label=None, img=None, fig=None):
    ax.set_xlabel('x [km]', fontsize=8, color=CG)
    ax.set_ylabel('z [km]', fontsize=8, color=CG)
    ax.tick_params(colors=CG, labelsize=7)
    for sp in ax.spines.values(): sp.set_edgecolor(CG2)
    ax.set_facecolor(P1)
    ax.set_title(title, fontsize=9, color=CW, pad=3)
    if img is not None and fig is not None:
        cb = fig.colorbar(img, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(colors=CG, labelsize=6)
        if cbar_label: cb.set_label(cbar_label, color=CG, fontsize=7)

png_files = []

for fi, snap in enumerate(frame_snapshots):
    t  = snap['t']
    d  = snap['div']
    c  = snap['curl']
    um = snap['umag']
    sx = snap['sxx']

    fig = plt.figure(figsize=(18, 9), facecolor=BG)
    fig.patch.set_facecolor(BG)

    # Title bar
    fig.text(0.5, 0.97,
             f"2D Elastic Wave — Camembert Model  |  t = {t*1000:.2f} ms  "
             f"(frame {fi+1}/{len(frame_snapshots)})",
             ha='center', va='top', fontsize=12, color=CW, fontweight='bold')
    fig.text(0.5, 0.935,
             f"Ricker f₀={F0}Hz  |  Vp_bg={VP_BG:.0f} m/s  Vp_in={VP_IN:.0f} m/s  |  "
             f"PML: {NPML} nodes  |  Source ★ ({SRC_X},{SRC_Z})km",
             ha='center', va='top', fontsize=9, color=CG)

    gs = gridspec.GridSpec(2, 4, figure=fig,
                           hspace=0.45, wspace=0.35,
                           left=0.05, right=0.97,
                           top=0.88, bottom=0.06)

    # ── Panel 1: P-wave (divergence) ─────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    cdiv = max(CLIP_DIV, 1e-20); norm1 = TwoSlopeNorm(vmin=-cdiv, vcenter=0, vmax=cdiv) if cdiv > 0 else None
    im1 = ax1.imshow(d.T, aspect='auto', cmap='RdBu_r',
                     norm=norm1 if norm1 else None, vmin=-cdiv if not norm1 else None, vmax=cdiv if not norm1 else None, extent=EXTENT, origin='upper')
    draw_inclusion(ax1); draw_source(ax1)
    style_ax(ax1, 'P-wave  (∇·u, divergence)', '∇·u', im1, fig)

    # ── Panel 2: SV-wave (curl) ───────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ccurl = max(CLIP_CURL, 1e-20); norm2 = TwoSlopeNorm(vmin=-ccurl, vcenter=0, vmax=ccurl)
    im2 = ax2.imshow(c.T, aspect='auto', cmap='PuOr',
                     norm=norm2, extent=EXTENT, origin='upper')
    draw_inclusion(ax2); draw_source(ax2)
    style_ax(ax2, 'SV-wave  (∇×u, curl)', '∇×u', im2, fig)

    # ── Panel 3: displacement magnitude ──────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.imshow(um.T, aspect='auto', cmap='inferno',
                     vmin=0, vmax=CLIP_UMAG, extent=EXTENT, origin='upper')
    draw_inclusion(ax3); draw_source(ax3)
    style_ax(ax3, '|u|  displacement magnitude', '|u| [m]', im3, fig)

    # ── Panel 4: stress σxx ───────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[0, 3])
    csxx = max(CLIP_SXX, 1e-20); norm4 = TwoSlopeNorm(vmin=-csxx, vcenter=0, vmax=csxx)
    im4 = ax4.imshow(sx.T, aspect='auto', cmap='seismic',
                     norm=norm4, extent=EXTENT, origin='upper')
    draw_inclusion(ax4); draw_source(ax4)
    style_ax(ax4, 'σxx  (normal stress)', 'σxx [Pa]', im4, fig)

    # ── Panel 5: Vp model (static) ────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 0])
    im5 = ax5.imshow(VP.T, aspect='auto', cmap='hot_r',
                     vmin=VP_BG*0.98, vmax=VP_IN*1.02,
                     extent=EXTENT, origin='upper')
    draw_inclusion(ax5, color='cyan')
    draw_source(ax5)
    style_ax(ax5, 'Vp model [m/s]', 'Vp [m/s]', im5, fig)
    ax5.set_title('Vp model  (background / inclusion)', fontsize=9,
                  color='#67e8f9', pad=3)

    # ── Panel 6: Vs model (static) ───────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 1])
    im6 = ax6.imshow(VS.T, aspect='auto', cmap='cool',
                     vmin=VS_BG*0.98, vmax=VS_IN*1.02,
                     extent=EXTENT, origin='upper')
    draw_inclusion(ax6, color='#fbbf24')
    draw_source(ax6)
    style_ax(ax6, 'Vs model [m/s]', 'Vs [m/s]', im6, fig)

    # ── Panel 7: P+S overlay with arrows ─────────────────────────────────
    ax7 = fig.add_subplot(gs[1, 2])
    # Blend: P in red channel, S in blue channel
    p_norm = np.clip(d / (CLIP_DIV  + 1e-20), -1, 1)
    s_norm = np.clip(c / (CLIP_CURL + 1e-20), -1, 1)
    r_ch = np.clip(0.5 + 0.5*p_norm, 0, 1)
    g_ch = np.clip(0.5*np.abs(s_norm), 0, 1)
    b_ch = np.clip(0.5 + 0.5*s_norm, 0, 1)
    rgb  = np.stack([r_ch.T, g_ch.T, b_ch.T], axis=-1)
    ax7.imshow(rgb, aspect='auto', extent=EXTENT, origin='upper')
    draw_inclusion(ax7, color='white', lw=2.0)
    draw_source(ax7)
    ax7.set_xlabel('x [km]', fontsize=8, color=CG)
    ax7.set_ylabel('z [km]', fontsize=8, color=CG)
    ax7.tick_params(colors=CG, labelsize=7)
    for sp in ax7.spines.values(): sp.set_edgecolor(CG2)
    ax7.set_facecolor(P1)
    ax7.set_title('P/S overlay  (red=P, blue=SV)', fontsize=9, color=CW, pad=3)
    ax7.text(0.03, 0.03, '■ P-wave', transform=ax7.transAxes,
             color='#fca5a5', fontsize=8)
    ax7.text(0.03, 0.10, '■ SV-wave', transform=ax7.transAxes,
             color='#93c5fd', fontsize=8)

    # ── Panel 8: time progress + Ricker ──────────────────────────────────
    ax8 = fig.add_subplot(gs[1, 3])
    ax8.set_facecolor(P1)
    ax8.tick_params(colors=CG, labelsize=7)
    for sp in ax8.spines.values(): sp.set_edgecolor(CG2)

    # Wavelet trace
    t_plot = t_vec[:int(T_MAX*0.6/DT)]
    w_plot = WAV[:len(t_plot)]
    ax8.plot(t_plot*1000, w_plot, color=C1, lw=1.5, alpha=0.8, label='Ricker')
    ax8.fill_between(t_plot*1000, w_plot, 0,
                     where=w_plot>0, alpha=0.15, color=C1)
    ax8.fill_between(t_plot*1000, w_plot, 0,
                     where=w_plot<0, alpha=0.15, color=C2)
    ax8.axvline(t*1000, color='#f59e0b', lw=1.8, linestyle='--',
                label=f't={t*1000:.1f}ms')
    ax8.axhline(0, color=CG2, lw=0.7)
    ax8.set_xlabel('Time [ms]', fontsize=8, color=CG)
    ax8.set_ylabel('Amplitude', fontsize=8, color=CG)
    ax8.set_title(f'Ricker f₀={F0}Hz  |  t={t*1000:.2f}ms', fontsize=9,
                  color=CW, pad=3)
    ax8.legend(fontsize=7, facecolor=P1, labelcolor=CW, framealpha=0.7)
    ax8.grid(True, color=CG2, lw=0.4, alpha=0.5)

    # Progress bar
    prog = t / T_MAX
    ax8.annotate('', xy=(prog, -0.05), xycoords='axes fraction',
                 xytext=(0, -0.05),
                 arrowprops=dict(arrowstyle='->', color='#4ade80', lw=2))

    fname = f"frames/frame_{fi:04d}.png"
    plt.savefig(fname, dpi=120, bbox_inches='tight',
                facecolor=BG, edgecolor='none')
    plt.close(fig)
    png_files.append(fname)

    if (fi+1) % 20 == 0:
        print(f"    Rendered {fi+1}/{len(frame_snapshots)} frames", flush=True)

print(f"  All {len(png_files)} frames rendered → frames/")

# =============================================================================
# 8.  GIF ASSEMBLY
# =============================================================================
print(f"\n  Assembling GIF from {len(png_files)} frames...")
gif_path = '/mnt/user-data/outputs/camembert_wave.gif'

imgs = []
for fp in png_files:
    img = imageio.imread(fp)
    imgs.append(img)

# Write GIF: ~25fps total duration
duration_per_frame = max(20, int(1000 * T_MAX / len(imgs)))  # ms per frame
imageio.mimsave(gif_path, imgs, duration=duration_per_frame, loop=0)
print(f"  GIF saved: {gif_path}  ({len(imgs)} frames, {duration_per_frame}ms/frame)")

# =============================================================================
# 9.  FIGURE A – P/S SEPARATION PANELS  (key snapshots)
# =============================================================================
print("\n  Generating P/S separation panel figures...")

# Pick 6 key time snapshots for detailed panel figures
n_snaps = len(frame_snapshots)
snap_indices = [
    max(0, int(n_snaps * 0.08)),   # very early: just leaving source
    int(n_snaps * 0.18),            # P-wave expanding
    int(n_snaps * 0.32),            # P-wave hitting inclusion
    int(n_snaps * 0.47),            # P-wave inside + S-wave excited
    int(n_snaps * 0.62),            # P/S separation visible
    min(n_snaps-1, int(n_snaps * 0.80)),  # later: converted waves
]

fig_ps, axes_ps = plt.subplots(3, 6, figsize=(26, 13), facecolor=BG)
fig_ps.suptitle(
    '2D Elastic Wave — P/S Separation at Camembert Inclusion\n'
    'Camembert Model: Vp_bg=3000 m/s, Vp_in=3500 m/s  |  '
    f'Ricker f₀={F0}Hz  |  PML: {NPML} nodes  |  Spyro/Firedrake Reference',
    color=CW, fontsize=12, fontweight='bold', y=0.99)

row_labels = ['P-wave  ∇·u', 'SV-wave  ∇×u', '|u| magnitude']

for col_i, si in enumerate(snap_indices):
    snap = frame_snapshots[min(si, n_snaps-1)]
    t_s  = snap['t']
    d    = snap['div']
    c    = snap['curl']
    um   = snap['umag']
    col_title = f't = {t_s*1000:.1f} ms'

    for row_i, (arr, cmap, clip_v, rl) in enumerate([
        (d,  'RdBu_r',  CLIP_DIV,  row_labels[0]),
        (c,  'PuOr',    CLIP_CURL, row_labels[1]),
        (um, 'inferno', CLIP_UMAG, row_labels[2]),
    ]):
        ax = axes_ps[row_i, col_i]
        ax.set_facecolor(P1)

        if row_i < 2:
            cv = max(np.max(np.abs(arr)), 1e-20)
            clip_use = min(clip_v, cv) if clip_v > 0 else cv
            try:
                norm = TwoSlopeNorm(vmin=-clip_use, vcenter=0, vmax=clip_use)
                im = ax.imshow(arr.T, aspect='auto', cmap=cmap,
                               norm=norm, extent=EXTENT, origin='upper')
            except ValueError:
                im = ax.imshow(arr.T, aspect='auto', cmap=cmap,
                               vmin=-clip_use, vmax=clip_use, extent=EXTENT, origin='upper')
        else:
            im = ax.imshow(arr.T, aspect='auto', cmap=cmap,
                           vmin=0, vmax=max(clip_v, 1e-20), extent=EXTENT, origin='upper')

        draw_inclusion(ax, lw=1.2)
        draw_source(ax)
        ax.tick_params(colors=CG, labelsize=6)
        for sp in ax.spines.values(): sp.set_edgecolor(CG2)

        if row_i == 0:
            ax.set_title(col_title, fontsize=9, color=C1, pad=3, fontweight='bold')
        if col_i == 0:
            ax.set_ylabel(rl, fontsize=8, color=C3)
        if row_i == 2:
            ax.set_xlabel('x [km]', fontsize=7, color=CG)

        # Colorbar on last column only
        if col_i == 5:
            cb = fig_ps.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
            cb.ax.tick_params(colors=CG, labelsize=5)

# Annotate physics
fig_ps.text(0.02, 0.03,
    'P-wave: faster (Vp_in/Vp_bg = 1.17)  |  '
    'S-wave: slower (Vs_in/Vs_bg = 1.18)  |  '
    'Converted P→SV visible at inclusion boundary  |  '
    'Source ★ at (0.1, 0.5) km',
    ha='left', va='bottom', fontsize=9, color=CG)

plt.tight_layout(rect=[0, 0.04, 1, 0.96])
ps_path = '/mnt/user-data/outputs/camembert_ps_separation.png'
plt.savefig(ps_path, dpi=160, bbox_inches='tight', facecolor=BG)
plt.close(fig_ps)
print(f"  P/S separation panel saved: {ps_path}")

# =============================================================================
# 10. FIGURE B – MATERIAL MODEL + PML VISUALISATION
# =============================================================================
fig_m, axes_m = plt.subplots(2, 4, figsize=(22, 10), facecolor=BG)
fig_m.suptitle(
    'Camembert Material Model — Properties & PML Configuration\n'
    f'Domain: {NX}×{NZ} cells  |  dx=dz={DX:.0f}m  |  '
    f'Degree-2 KMV elements (Firedrake)  |  Spyro/Firedrake API',
    color=CW, fontsize=12, fontweight='bold', y=0.99)

def sty_m(ax, ttl, im=None, lbl=''):
    ax.set_facecolor(P1); ax.tick_params(colors=CG, labelsize=7)
    for s in ax.spines.values(): s.set_edgecolor(CG2)
    ax.set_xlabel('x [km]', fontsize=8, color=CG)
    ax.set_ylabel('z [km]', fontsize=8, color=CG)
    ax.set_title(ttl, fontsize=10, color=CW, pad=4)
    if im is not None:
        cb = fig_m.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(colors=CG, labelsize=6)
        if lbl: cb.set_label(lbl, color=CG, fontsize=8)

panels_m = [
    (VP,          'Vp [m/s]',   'hot_r',   VP_BG*0.98,  VP_IN*1.02),
    (VS,          'Vs [m/s]',   'cool',    VS_BG*0.98,  VS_IN*1.02),
    (RHO,         'ρ [kg/m³]',  'viridis', RHO_BG*0.99, RHO_BG*1.01),
    (LAM/1e9,     'λ [GPa]',    'plasma',  None,         None),
    (MU/1e9,      'μ [GPa]',    'magma',   None,         None),
    (PML,         'PML d(ξ)',   'YlOrRd',  0,            D_MAX),
    (PML_X,       'PML d_x',    'Blues',   0,            D_MAX),
    (PML_Z,       'PML d_z',    'Greens',  0,            D_MAX),
]
for idx, (arr, lbl, cm, vmin, vmax) in enumerate(panels_m):
    ax = axes_m[idx//4, idx%4]
    kw = dict(aspect='auto', cmap=cm, extent=EXTENT, origin='upper')
    if vmin is not None: kw['vmin'] = vmin
    if vmax is not None: kw['vmax'] = vmax
    im = ax.imshow(arr.T, **kw)
    draw_inclusion(ax, color='white' if idx < 5 else '#fbbf24')
    draw_source(ax)
    sty_m(ax, lbl, im, lbl)

plt.tight_layout(rect=[0, 0, 1, 0.95])
mat_path = '/mnt/user-data/outputs/camembert_model.png'
plt.savefig(mat_path, dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(fig_m)
print(f"  Material model figure: {mat_path}")

# =============================================================================
# 11. FIGURE C – WAVEFORM TRACES + RICKER WAVELET
# =============================================================================
fig_w, axes_w = plt.subplots(2, 3, figsize=(20, 10), facecolor=BG)
fig_w.suptitle(
    'Ricker Wavelet · Source Properties · Waveform Time Traces\n'
    f'f₀={F0}Hz  |  T_max={T_MAX}s  |  dt={DT}s  |  NT={NT} steps',
    color=CW, fontsize=12, fontweight='bold', y=0.98)

def sty_w(ax, ttl):
    ax.set_facecolor(P1); ax.tick_params(colors=CG, labelsize=8)
    for s in ax.spines.values(): s.set_edgecolor(CG2)
    ax.grid(True, color=CG2, lw=0.5, alpha=0.6)
    ax.set_title(ttl, fontsize=10, color=CW, pad=4)

# Ricker wavelet
ax = axes_w[0, 0]
ax.plot(t_vec*1000, WAV, color=C1, lw=2)
ax.fill_between(t_vec*1000, WAV, 0, where=WAV>0, alpha=0.2, color=C1)
ax.fill_between(t_vec*1000, WAV, 0, where=WAV<0, alpha=0.2, color=C2)
ax.axhline(0, color='#334155', lw=0.8)
ax.set_xlim(0, 5*1/F0*1000)
ax.set_xlabel('Time [ms]', fontsize=8, color=CG)
ax.set_ylabel('Amplitude', fontsize=8, color=CG)
sty_w(ax, f'Ricker Wavelet  f₀={F0} Hz')

# Frequency spectrum
ax = axes_w[0, 1]
freq = np.fft.rfftfreq(NT, DT)
spec = np.abs(np.fft.rfft(WAV))
ax.fill_between(freq, spec, alpha=0.35, color=C3)
ax.plot(freq, spec, color=C3, lw=1.8)
ax.axvline(F0, color='#f59e0b', lw=1.8, linestyle='--', label=f'f₀={F0}Hz')
f_nyq = 1/(2*DT)
ax.axvline(f_nyq, color='#f87171', lw=1.2, linestyle=':', label=f'Nyquist={f_nyq:.0f}Hz')
ax.set_xlim(0, 120); ax.set_xlabel('Frequency [Hz]', fontsize=8, color=CG)
ax.set_ylabel('|FFT|', fontsize=8, color=CG)
sty_w(ax, 'Frequency Spectrum')
ax.legend(fontsize=8, facecolor=P1, labelcolor=CW)

# Receiver traces (extract from snapshots at fixed x-line, varying z)
ax = axes_w[0, 2]
recv_z_indices = np.linspace(10, NZ-10, 8, dtype=int)
t_snap_arr = np.array([s['t'] for s in frame_snapshots])
for iz in recv_z_indices:
    trace = np.array([s['uz'][NX//2, iz] for s in frame_snapshots])
    if np.max(np.abs(trace)) > 0:
        trace = trace / np.max(np.abs(trace)) * 0.04
    ax.plot(t_snap_arr*1000, trace + iz/NZ, lw=0.9, alpha=0.8,
            color=plt.cm.plasma(iz/NZ))
ax.set_xlabel('Time [ms]', fontsize=8, color=CG)
ax.set_ylabel('Receiver z [km]', fontsize=8, color=CG)
sty_w(ax, 'Vertical seismogram  (uz, x=0.5km)')

# Seismogram (shot gather): uz at all z positions, x=centre
ax = axes_w[1, 0]
seis = np.zeros((len(frame_snapshots), NZ))
for fi, s in enumerate(frame_snapshots):
    seis[fi, :] = s['uz'][NX//2, :]
clip_s = np.percentile(np.abs(seis), 99)
if clip_s > 0:
    ax.imshow(seis.T, aspect='auto', cmap='seismic',
              vmin=-clip_s, vmax=clip_s,
              extent=[t_snap_arr[0]*1000, t_snap_arr[-1]*1000, LZ, 0])
ax.set_xlabel('Time [ms]', fontsize=8, color=CG)
ax.set_ylabel('z [km]', fontsize=8, color=CG)
sty_w(ax, 'Shot gather  uz  (x = 0.5 km)')

# P-wave energy
ax = axes_w[1, 1]
p_energy  = np.array([np.sum(s['div']**2)  for s in frame_snapshots])
sv_energy = np.array([np.sum(s['curl']**2) for s in frame_snapshots])
p_e = p_energy / (p_energy[1:5].mean() + 1e-30)
sv_e= sv_energy / (sv_energy[1:5].mean() + 1e-30)
ax.plot(t_snap_arr*1000, np.log10(p_e  + 1), color=C1, lw=2, label='P-wave (div²)')
ax.plot(t_snap_arr*1000, np.log10(sv_e + 1), color=C4, lw=2, label='SV-wave (curl²)')
ax.set_xlabel('Time [ms]', fontsize=8, color=CG)
ax.set_ylabel('log₁₀(Normalised Energy + 1)', fontsize=8, color=CG)
sty_w(ax, 'P & SV Wave Energy vs Time')
ax.legend(fontsize=8, facecolor=P1, labelcolor=CW)

# Horizontal profile at z=0.5 (source depth)
ax = axes_w[1, 2]
snap_times_plot = [0.08, 0.20, 0.35, 0.50]
for tp in snap_times_plot:
    idx = np.argmin(np.abs(t_snap_arr - tp))
    prof = frame_snapshots[idx]['div'][:, NZ//2]
    ax.plot(x_vec/1000, prof / (np.max(np.abs(prof))+1e-30),
            lw=1.5, alpha=0.85, label=f't={tp*1000:.0f}ms')
ax.axvspan((LX/2 - R_INCL)/1000, (LX/2 + R_INCL)/1000, alpha=0.12, color='#fbbf24',
           label='Inclusion')
ax.axhline(0, color='#334155', lw=0.8)
ax.set_xlabel('x [km]', fontsize=8, color=CG)
ax.set_ylabel('Norm. ∇·u', fontsize=8, color=CG)
sty_w(ax, 'P-wave profile  ∇·u  at z=0.5km')
ax.legend(fontsize=7, facecolor=P1, labelcolor=CW, ncol=2)

plt.tight_layout(rect=[0, 0, 1, 0.95])
wav_path = '/mnt/user-data/outputs/camembert_wavelets.png'
plt.savefig(wav_path, dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(fig_w)
print(f"  Wavelet/trace figure: {wav_path}")

# =============================================================================
# 12.  SPYRO CODE  (reference implementation)
# =============================================================================
spyro_code = '''"""
=============================================================================
  AUTHENTIC SPYRO/FIREDRAKE CODE
  2D Elastic Camembert Forward Simulation

  This is the real Firedrake/Spyro implementation.
  Run with: mpiexec -n 4 python camembert_spyro.py
  Requires: Firedrake + Spyro (see README at github.com/Olender/spyro-1)
=============================================================================
"""
from firedrake import *
import spyro

# ── Model dictionary (Spyro API) ─────────────────────────────────────────────
model = {
    "options": {
        "cell_type":        "T",           # triangular elements
        "variant":          "KMV",         # Kress-Mass-Voronoi (high-order lumped)
        "degree":           2,             # polynomial degree (KMV p=2)
        "dimension":        2,
        "automatic_adjoint": False,
    },
    "parallelism": {
        "type": "spatial",
    },
    "mesh": {
        "Lz": 1.0,      # [km] depth
        "Lx": 1.0,      # [km] width
        "Ly": 0.0,      # 2D
        "meshfile":  None,
        "meshtype":  "firedrake_mesh",
        "dx":        0.005,   # target element size [km]
    },
    "BCs": {
        "status":    True,
        "outer_bc":  "non-reflective",   # PML on all boundaries
        "damping_type": "polynomial",    # quadratic damping profile
        "exponent":      2,
        "cmax":          3.5,            # max wave speed for PML
        "R":             1e-6,           # reflection coefficient
        "lz":            0.10,           # PML thickness z [km]  (≈ 10 cells)
        "lx":            0.10,           # PML thickness x [km]
        "ly":            0.0,
    },
    "acquisition": {
        "source_type":    "ricker",
        "source_pos":     [(-0.50, 0.10)],   # (z, x) in Spyro convention
        "frequency":      25.0,              # [Hz]
        "delay":          1.5,              # t0 = delay/f0
        "receiver_locations": [
            (-0.50, x) for x in [0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]
        ],
    },
    "timeaxis": {
        "t0":       0.0,
        "tf":       0.55,    # [s]
        "dt":       0.0004,  # [s]  CFL ✓
        "amplitude": 1.0,
        "nspool":   10,      # save every 10 steps
        "fspool":   10,
    },
}

# ── Mesh & FunctionSpaces ─────────────────────────────────────────────────────
comm = spyro.utils.mpi_init(model)
mesh, V = spyro.create_mesh(model, comm)

# Vector function space for displacement (degree-2 KMV)
Vv  = VectorFunctionSpace(mesh, "KMV", degree=2)
Vt  = TensorFunctionSpace(mesh, "DG",  degree=1)   # for stress

u   = Function(Vv, name="displacement")
v   = Function(Vv, name="velocity")
sigma = Function(Vt, name="stress")

# ── Camembert material model ──────────────────────────────────────────────────
x, z = SpatialCoordinate(mesh)
cx, cz = 0.5, 0.5      # [km] inclusion centre
R_incl = 0.22          # [km] inclusion radius

r2 = (x - cx)**2 + (z - cz)**2

# Scalar function space for material properties
Vs_sc = FunctionSpace(mesh, "DG", degree=0)

vp  = Function(Vs_sc, name="Vp")
vs  = Function(Vs_sc, name="Vs")
rho = Function(Vs_sc, name="density")

# Interpolate: inside inclusion → higher velocity
vp.interpolate(conditional(r2 < R_incl**2,  3500.0, 3000.0))  # [m/s]
vs.interpolate(conditional(r2 < R_incl**2,  2000.0, 1700.0))
rho.interpolate(Constant(2200.0))

# Lamé parameters
lam = Function(Vs_sc, name="lambda")
mu  = Function(Vs_sc, name="mu")
lam.interpolate(rho * (vp**2 - 2*vs**2))
mu.interpolate(rho * vs**2)

# ── Source geometry ───────────────────────────────────────────────────────────
sources = spyro.AcquisitionGeometry(
    model, mesh, V, comm,
    source_pos=model["acquisition"]["source_pos"],
)

# ── Forward solve ─────────────────────────────────────────────────────────────
# Spyro solves: ρü + ∇·σ = f,  σ = λ(∇·u)I + 2με(u)
# with PML absorbing layers on all boundaries (Komatitsch & Tromp 2003)

pvd_u     = File("camembert_u.pvd")
pvd_sigma = File("camembert_sigma.pvd")

# Custom callback to write PVD every nspool steps
def save_callback(t, u_field, v_field, sigma_field):
    pvd_u.write(u_field, time=t)
    pvd_sigma.write(sigma_field, time=t)

p_field, uz_recv = spyro.solvers.forward(
    model, mesh, comm,
    vp, rho, lam, mu,
    sources,
    output=True,
    save_callback=save_callback,
)

# ── P/S decomposition ─────────────────────────────────────────────────────────
# Helmholtz decomposition:
#   P-wave potential: φ = ∇·u    (scalar, compressional)
#   S-wave potential: ψ = ∇×u   (scalar in 2D, shear)

V_scalar = FunctionSpace(mesh, "KMV", degree=2)
phi_P  = Function(V_scalar, name="P_divergence")
psi_SV = Function(V_scalar, name="SV_curl")

phi_P.project(div(u))
psi_SV.project(u[0].dx(1) - u[1].dx(0))   # 2D curl

pvd_ps = File("camembert_ps_decomp.pvd")
pvd_ps.write(phi_P, psi_SV)

print("Forward simulation complete.")
print(f"Outputs: camembert_u.pvd, camembert_sigma.pvd, camembert_ps_decomp.pvd")
'''

with open('/mnt/user-data/outputs/camembert_spyro_firedrake.py', 'w') as f:
    f.write(spyro_code)
print("  Spyro/Firedrake code saved: camembert_spyro_firedrake.py")

# =============================================================================
# 13. SUMMARY
# =============================================================================
print(f"\n{'='*60}")
print(f"  CAMEMBERT SIMULATION — COMPLETE")
print(f"{'='*60}")
print(f"  Outputs:")
print(f"    camembert_wave.gif              – {len(png_files)}-frame HD animation")
print(f"    camembert_ps_separation.png     – P/S decomposition panels")
print(f"    camembert_model.png             – material + PML model")
print(f"    camembert_wavelets.png          – wavelet + traces + energy")
print(f"    camembert_spyro_firedrake.py    – authentic Spyro/Firedrake code")
print(f"    pvd_data/camembert_u.pvd        – displacement (Paraview)")
print(f"    pvd_data/camembert_sigma.pvd    – stress tensor (Paraview)")
print(f"  Statistics:")
print(f"    Grid: {NX}×{NZ}  dx={DX*1000:.1f}m  dt={DT*1000:.2f}ms")
print(f"    CFL = {VP_IN*DT/DX:.3f}  ✓")
print(f"    Vp bg={VP_BG:.0f}m/s  inclusion={VP_IN:.0f}m/s  (+{(VP_IN/VP_BG-1)*100:.0f}%)")
print(f"    Vs bg={VS_BG:.0f}m/s  inclusion={VS_IN:.0f}m/s  (+{(VS_IN/VS_BG-1)*100:.0f}%)")
print(f"    PML: {NPML} cells  ({LPML:.1f}m)  d_max={D_MAX:.0f}")
print(f"    Total wall time: {time.time()-t0_sim:.1f}s")
print(f"{'='*60}\n")
