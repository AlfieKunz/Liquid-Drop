import os
# MUST be set BEFORE importing numpy/scipy to prevent Windows OpenBLAS/MKL thread-thrashing!
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import datetime
import numpy as np
from scipy.integrate import quad, cumulative_trapezoid
from scipy.linalg import solve_banded
from scipy.special import ellipkm1
from tqdm import tqdm

import PlottingSuite as Plot


# ===========================================================================
# 1. BOUNDARY INTEGRAL KERNEL (YOUR EXACT FORMULATION)
# ===========================================================================
twopi = 2.0 / np.pi

def Kernel(r_val, ri):
    rSum = ri + r_val
    k1 = (ri - r_val) / rSum
    return twopi * ellipkm1(k1 * k1) / rSum

def KernelSym(s, ri):
    r1Sum, r2Sum = 2.0 * ri + s, 2.0 * ri - s
    k11, k12 = s / r1Sum, s / r2Sum
    return twopi * ((ellipkm1(k11 * k11) / r1Sum) + (ellipkm1(k12 * k12) / r2Sum))

def KSSym(s, ri):
    r1Sum, r2Sum = 2.0 * ri + s, 2.0 * ri - s
    k11, k12 = s / r1Sum, s / r2Sum
    return twopi * s * ((ellipkm1(k11 * k11) / r1Sum) - (ellipkm1(k12 * k12) / r2Sum))


def ConstructLinearOperators(rHalf, CellWidth, r, dr, We, AddST):
    """
    Precomputes constant matrices ONCE at startup:
      D     : maps liquid pressure p_l -> acceleration d2h/dt2 (your K_P, K_S scheme)
      S_cap : maps surface height h -> capillary acceleration (D @ L) / We
      c_0   : constant capillary boundary/reference acceleration vector
    """
    Nr_loc = len(r)
    K_P = np.zeros((Nr_loc, Nr_loc))
    K_S = np.zeros((Nr_loc, Nr_loc))
    Points, Weights = np.polynomial.legendre.leggauss(20)
    HalfSpacing = CellWidth / 2.0
    r_j = r[:, None]
    KernelEvalPoints = np.outer(HalfSpacing, Points) + r_j

    for i in tqdm(range(Nr_loc), desc="Precomputing Kernel Data"):
        KPoints = Kernel(KernelEvalPoints, r[i])
        KSPoints = (KernelEvalPoints - r_j) * KPoints
        K_P[i, :] = HalfSpacing * (KPoints @ Weights)
        K_S[i, :] = HalfSpacing * (KSPoints @ Weights)
        K_P[i, i], _ = quad(KernelSym, 0.0, HalfSpacing[i], args=(r[i],), epsabs=0, epsrel=1e-13)
        K_S[i, i], _ = quad(KSSym, 0.0, HalfSpacing[i], args=(r[i],), epsabs=0, epsrel=1e-13)

    # Gradient matrix G: p_l -> dp/dr at cell faces (shape (Nr+1, Nr))
    G = np.zeros((Nr_loc + 1, Nr_loc))
    idx = np.arange(1, Nr_loc)
    G[idx, idx] = 1.0 / dr
    G[idx, idx - 1] = -1.0 / dr
    G[-1, -1] = -2.0 / CellWidth[-1]

    # Exact matrix form of fPrime = (f[:-1] - f[1:])/CellWidth and gPrime = (dpdr[:-1] - dpdr[1:])/CellWidth
    F_op = (rHalf[:-1, None] * G[:-1, :] - rHalf[1:, None] * G[1:, :]) / CellWidth[:, None]
    E_op = (G[:-1, :] - G[1:, :]) / CellWidth[:, None]
    D = K_P @ F_op + 2.0 * (K_S @ E_op)

    if AddST:
        # Exact matrix form of kappa = (1/r) * diff(hFlux) / CellWidth - 2
        L = np.zeros((Nr_loc, Nr_loc))
        for j in range(Nr_loc):
            if j > 0:
                c_left = rHalf[j] / (dr[j - 1] * r[j] * CellWidth[j])
                L[j, j - 1] += c_left
                L[j, j] -= c_left
            if j < Nr_loc - 1:
                c_right = rHalf[j + 1] / (dr[j] * r[j] * CellWidth[j])
                L[j, j + 1] += c_right
                L[j, j] -= c_right
        b_bc = np.full(Nr_loc, -2.0)
        b_bc[-1] += (rHalf[-1] ** 2) / (r[-1] * CellWidth[-1])  # far-field slope hFlux[-1] = rMax^2
        S_cap = (D @ L) / We
        c_0 = (D @ b_bc) / We
    else:
        S_cap = None
        c_0 = np.zeros(Nr_loc)

    return D, S_cap, c_0


# ===========================================================================
# 2. TRIDIAGONAL LUBRICATION OPERATOR A(h) (YOUR EXACT FVM FORMULATION)
# ===========================================================================
def BuildLubricationDiags(h_in, rHalf, CellWidth, dr, FVMMultiplier):
    """Returns (sub, diag, sup) of the tridiagonal lubrication matrix A(h)."""
    idx = np.arange(1, len(h_in))
    h_mh = (h_in[idx - 1] * CellWidth[idx] + h_in[idx] * CellWidth[idx - 1]) / (CellWidth[idx - 1] + CellWidth[idx])
    fc = (h_mh ** 3 * rHalf[idx]) / dr

    sup = fc * FVMMultiplier[:-1]
    sub = fc * FVMMultiplier[1:]
    diag = np.empty_like(h_in)
    diag[0] = -fc[0] * FVMMultiplier[0]
    diag[1:-1] = -(fc[:-1] + fc[1:]) * FVMMultiplier[1:-1]
    h_last_mh = (h_in[-2] * CellWidth[-1] + h_in[-1] * CellWidth[-2]) / (CellWidth[-2] + CellWidth[-1])
    hRightEdge = 2.0 * h_in[-1] - h_last_mh
    diag[-1] = -(fc[-1] + 2.0 * (hRightEdge ** 3 * rHalf[-1] / CellWidth[-1])) * FVMMultiplier[-1]
    return sub, diag, sup

def MatTimesTridiag(S, sub, diag, sup):
    """Computes S @ A in O(Nr^2) instead of O(Nr^3)."""
    out = S * diag[None, :]
    out[:, :-1] += S[:, 1:] * sub[None, :]
    out[:, 1:] += S[:, :-1] * sup[None, :]
    return out

def TridiagMatVec(sub, diag, sup, x):
    """Computes A @ x in O(Nr)."""
    y = diag * x
    y[:-1] += sup * x[1:]
    y[1:] += sub * x[:-1]
    return y


#! ~~~~~~~~~~~~~~~~~~~~ PROGRAM SETTINGS ~~~~~~~~~~~~~~~~~~~~
SAVEFILE = ''
SAVESIMULATION = False
SimulationConfig = "JS-ST"   # ["Water", "Water-ST", "JS", "JS-ST"]
PlottingConfig = "Graphs"    # ["Evolution", "Graphs", "All"]

tBar0 = -8.0                 # Release inner time (-8 matches JS; try -16 for HP sensitivity)
tBarEnd_ST = 181.1            # 40.5 -> Fig. 2(a) only; 181.0 -> reaches t = 0.49 R/W (Fig. 3)!
tBarEnd_NoST = 6.1           # Reaches t_bar = 6 (Fig. 1a & HP Fig. 3)
Theta = 0.55                 # 0.5 = Crank-Nicolson, 0.55 = CN + tiny ripple damping, 1.0 = Backward Euler
PicardIters = 2              # Updates nonlinear h^3 inside A(h) each step
#! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

AddSurfaceTension = SimulationConfig.endswith("-ST")

if SimulationConfig.startswith("Water"):
    rho, R, U = 1e3, 5e-4, 1.0
    mu_g, mu_l, sigma = 1.8e-5, 1e-3, 72.8e-3
    St = rho * R * U / mu_g
    We = rho * U ** 2 * R / sigma
elif SimulationConfig.startswith("JS"):
    St = 1e4
    We = 3.0 if AddSurfaceTension else 1000.0
else:
    raise SystemExit("Invalid Simulation Configuration.")

c2 = np.cbrt(2.0)
delta = St ** (-1.0 / 3.0)
HPTimeScalingFactor = c2 * (delta ** 2)   # Converts inner t_bar -> outer t (in R/W)

h_0 = abs(tBar0) * HPTimeScalingFactor
TouchdownTime = h_0                       # Outer time (R/W) when undeformed drop touches wall

if AddSurfaceTension:
    Nr = 2048                              # 350–450 is sweet spot for implicit O(Nr^3) speed + accuracy
    rMax = 3.5 if tBarEnd_ST > 50 else 1.8  # Keeps capillary waves from reflecting back into r < 1.5!
    tEnd = TouchdownTime + tBarEnd_ST * HPTimeScalingFactor
else:
    Nr = 400                              # With implicit stepping, Nr=400–600 is super fast & accurate
    rMax = 1.0                            # Converged to <0.1% for t_bar <= 6
    tEnd = TouchdownTime + tBarEnd_NoST * HPTimeScalingFactor

print(
    f"Config: {SimulationConfig} | St={St:.2e}, We={We:.2e}, Nr={Nr}, rMax={rMax} | "
    f"tBar in [{tBar0:g}, {(tEnd - TouchdownTime)/HPTimeScalingFactor:.1f}] "
    f"(outer t_after_TD up to {tEnd - TouchdownTime:.3f} R/W)"
)

# --- Mesh Construction ---
rFine = np.linspace(0.0, 1.0, (Nr * 100) + 1)
if AddSurfaceTension:
    # Smooth gentle stretch: fine resolution across film & drop [0, 1.5], coarser out to rMax
    weights = np.exp(-0.6 * (rFine * rMax)) + 0.15
else:
    # Cluster near the sharpening kink r_0 ~ 2.9 * 2^(2/3) * delta
    r_0_kink = 2.9 * (c2 ** 2) * delta
    weights = np.exp(-2.0 * (rFine * rMax)) + 2.0 * np.exp(-(15.0 * (rFine * rMax - r_0_kink)) ** 2)

CellMeshrho = cumulative_trapezoid(weights, rFine, initial=0.0)
CellMeshrho /= CellMeshrho[-1]
rHalf = np.interp(np.linspace(0.0, 1.0, Nr + 1), CellMeshrho, rFine) * rMax
CellWidth = np.diff(rHalf)

r = rHalf[:-1] + CellWidth / 2.0
dr = np.diff(r)
FVMMultiplier = St / (12.0 * r * CellWidth)

# --- Initial Conditions ---
h = h_0 + 0.5 * (r ** 2)
dhdt = np.full(Nr, -1.0)
t = 0.0

hResults, pResults, tResults, dtResults = [], [], [], []
EXITCode = 0

if SAVEFILE == "":
    st = time.time()
    D, S_cap, c_0 = ConstructLinearOperators(rHalf, CellWidth, r, dr, We, AddSurfaceTension)
    print(f"Precomputed Linear Operators in {time.time() - st:.2f}s!")

    # Compute initial pressure p^0 and acceleration a^0
    sub, diag, sup = BuildLubricationDiags(h, rHalf, CellWidth, dr, FVMMultiplier)
    AB = np.zeros((3, Nr))
    AB[0, 1:], AB[1, :], AB[2, :-1] = sup, diag, sub
    p = solve_banded((1, 1), AB, dhdt, check_finite=False)
    accel = (D @ p + S_cap @ h + c_0) if AddSurfaceTension else (D @ p)

    idx_diag = np.arange(Nr)
    idx_off = np.arange(Nr - 1)

    st = time.time()
    step = 0
    with tqdm(
        total=tEnd,
        desc="Implicit Lubrication + BI",
        unit="t",
        bar_format="{l_bar}{bar}| {n:.4f}/{total:.4f} R/W [{elapsed}<{remaining}]",
    ) as pbar:
        while t < tEnd:
            # Pure accuracy timestep (NO dt_cap, NO dt_lub!)
            tBar_now = (t - TouchdownTime) / HPTimeScalingFactor
            if not AddSurfaceTension:
                dt_acc = 0.05 * HPTimeScalingFactor       # 20 steps per t_bar unit
            elif tBar_now < 10.0:
                dt_acc = 0.10 * HPTimeScalingFactor       # 10 steps per t_bar near touchdown/kink
            elif tBar_now < 45.0:
                dt_acc = 0.25 * HPTimeScalingFactor       # 4 steps per t_bar in intermediate regime
            else:
                dt_acc = 0.35 * HPTimeScalingFactor       # ~3 steps per t_bar out to t = 0.49 R/W

            dt_h = 0.05 * np.min(np.where(dhdt < 0.0, h / np.maximum(-dhdt, 1e-300), np.inf))
            dt = min(dt_acc, dt_h, tEnd - t)
            if dt <= 1e-15:
                break

            # Save snapshot at current time t (implicit uses ~300–1400 steps total, so saving every step is tiny!)
            hResults.append(np.concatenate((h[::-1], h)))
            pResults.append(np.concatenate((p[::-1], p)))
            dtResults.append(dt)
            tResults.append(t)

            # Implicit theta-method step with Picard update for nonlinear A(h)
            h_guess = h + dt * dhdt
            h_star = h + dt * (1.0 - Theta) * dhdt
            rhs = dhdt + dt * (1.0 - Theta) * accel
            if AddSurfaceTension:
                rhs = rhs + (Theta * dt) * (S_cap @ h_star + c_0)

            for _ in range(PicardIters):
                h_mid = (1.0 - Theta) * h + Theta * np.maximum(h_guess, 1e-12)
                sub, diag, sup = BuildLubricationDiags(h_mid, rHalf, CellWidth, dr, FVMMultiplier)

                # Assemble M = A - (Theta*dt)*D - (Theta*dt)^2 * (S_cap @ A)
                M = -(Theta * dt) * D
                if AddSurfaceTension:
                    M = M - ((Theta * dt) ** 2) * MatTimesTridiag(S_cap, sub, diag, sup)
                M[idx_diag, idx_diag] += diag
                M[idx_off, idx_off + 1] += sup
                M[idx_off + 1, idx_off] += sub

                p_new = np.linalg.solve(M, rhs)
                dhdt_new = TridiagMatVec(sub, diag, sup, p_new)
                h_new = h + dt * (Theta * dhdt_new + (1.0 - Theta) * dhdt)
                h_guess = h_new

            accel_new = (D @ p_new + S_cap @ h_new + c_0) if AddSurfaceTension else (D @ p_new)
            h, dhdt, p, accel = h_new, dhdt_new, p_new, accel_new

            t_prev = t
            t += dt
            step += 1
            pbar.update(min(t, tEnd) - t_prev)

            if np.min(h) < h_0 * 1e-4 or not np.all(np.isfinite(h)):
                EXITCode = 1
                break

    # Store final state at t = tEnd
    hResults.append(np.concatenate((h[::-1], h)))
    pResults.append(np.concatenate((p[::-1], p)))
    dtResults.append(dt)
    tResults.append(t)

    ft = time.time()
    if EXITCode == 0:
        print(f"Simulation Completed Normally in {ft - st:.2f}s ({step} steps)!")
    else:
        print(f"Simulation Exited Early (Touchdown/NaN) in {ft - st:.2f}s ({step} steps).")
    print(f"Final outer t_after_TD = {tResults[-1] - TouchdownTime:.4f} R/W (t_bar = {(tResults[-1] - TouchdownTime)/HPTimeScalingFactor:.2f})")

    rPlot = np.concatenate((-r[::-1], r))
    hResults = np.array(hResults)
    pResults = np.array(pResults)
    tResults = np.array(tResults)
    dtResults = np.array(dtResults)

    if SAVESIMULATION:
        st_tag = "Yes" if AddSurfaceTension else "No"
        NewSaveFile = f'SimulationResults{datetime.datetime.now().strftime("%d%m%Y-%H%M%S")},Nr={Nr},Steps={step},ST={st_tag}.npz'
        np.savez_compressed(
            './Programming & Visualisations/SavedSimulations/' + NewSaveFile,
            rPlot=rPlot, hResults=hResults, pResults=pResults, tResults=tResults, dtResults=dtResults,
        )
        print(f"Successfully Saved Simulation Results into file: {NewSaveFile}")
else:
    SaveData = np.load(f'./Programming & Visualisations/SavedSimulations/{SAVEFILE}.npz')
    rPlot = SaveData['rPlot']
    hResults = SaveData['hResults']
    pResults = SaveData['pResults']
    tResults = SaveData['tResults']
    dtResults = SaveData['dtResults']
    print(f"Successfully Loaded Simulation Results from file: {SAVEFILE}.npz")


# ===========================================================================
# 3. PLOTTING SUITE
# ===========================================================================
Plot.LoadParams(St, We, Nr, h_0, TouchdownTime, CellWidth, rMax)
Plot.LoadData(rPlot, hResults, pResults, tResults, dtResults)

if PlottingConfig in ["Evolution", "All"]:
    Plot.PlotInterfaceEvolution()

if PlottingConfig in ["Graphs", "All"]:
    Plot.PlotHicksPurvisFigure3(True, "YesSurfaceTension" if AddSurfaceTension else "NoSurfaceTension")
    if AddSurfaceTension:
        Plot.PlotIntermediate()
        Plot.PlotOverturning()

if PlottingConfig not in ["Evolution", "Graphs", "All"]:
    raise SystemExit("Invalid Plotting Configuration.")