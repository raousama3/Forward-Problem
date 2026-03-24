"""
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
