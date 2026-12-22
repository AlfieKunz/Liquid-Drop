import time
import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded
from scipy.special import ellipkm1
from tqdm import tqdm
import datetime
from scipy.integrate import cumulative_trapezoid
import argparse, os

import PlottingSuite as Plot

import signal
stop_requested = False
def handle_sigint(signum, frame):
    global stop_requested
    stop_requested = True
signal.signal(signal.SIGINT, handle_sigint)


# import warnings
# from scipy.integrate import IntegrationWarning
# warnings.filterwarnings("ignore", category=IntegrationWarning)

# Note: use numba-scipy for scipy function! :)

twopi = 2 / np.pi
def Kernel(r, ri):
    rSum = ri + r
    k1 = (ri - r) / rSum # Do I do the min / max formula? NO!!!!
    return twopi * ellipkm1(k1 * k1) / rSum
def KS(r, ri, rj):
    return (r - rj) * Kernel(r, ri)
def KernelSym(s, ri):
    r1Sum, r2Sum = 2.0*ri + s, 2.0*ri - s
    k11, k12 = s / r1Sum, s / r2Sum # k11 should be -..., but this gets squares so we're fine :)
    return twopi * ((ellipkm1(k11 * k11) / r1Sum) + (ellipkm1(k12 * k12) / r2Sum))
    return Kernel(ri + s, ri) + Kernel(ri - s, ri)
def KSSym(s, ri):
    r1Sum, r2Sum = 2.0*ri + s, 2.0*ri - s
    k11, k12 = s / r1Sum, s / r2Sum # k11 should be -..., but this gets squares so we're fine :)
    return twopi * s * ((ellipkm1(k11 * k11) / r1Sum) - (ellipkm1(k12 * k12) / r2Sum))
    return s * (Kernel(ri + s, ri) - Kernel(ri - s, ri))

def ConstructKernel():
    K_P = np.zeros((Nr, Nr))
    K_S = np.zeros((Nr, Nr))
    Points, Weights = np.polynomial.legendre.leggauss(20)
    HalfSpacing = CellWidth / 2
    # Precomputes all the evaluation points r = r', using Legendre Leggauss Points. This works by calculating the
    # outer product of HalfSpacing and Points (local delta evaluation points within each r_{j-1/2} -> r_{j+1/2} cell)
    # Then, we add the central r evaluation points to centre them ([:, None] adds to each row, reflecting HalfSpacing).
    r_j = r[:, None] # And r_i = r.
    KernelEvalPoints = np.outer(HalfSpacing, Points) + r_j    
    for i in tqdm(range(Nr), desc="Precomputing Kernel Data"):        
        # Use legendre leggauss for all elements, via the dot product to make things vectorised.
        KPoints = Kernel(KernelEvalPoints, r[i])
        KSPoints = (KernelEvalPoints - r_j) * KPoints
        K_P[i, :] = HalfSpacing * (KPoints @ Weights)
        K_S[i, :] = HalfSpacing * (KSPoints @ Weights)
    
        # Fill in the i = j areas to deal with the Logarithmic Singularity, using Scipy Quad.
        # Note that I use epsabs=1e-16 in the second of these as there is lots of symmetry around the pole.
        K_P[i,i], _ = quad(KernelSym, 0, HalfSpacing[i], args=(r[i],), epsabs=0, epsrel=1e-13)
        K_S[i,i], _ = quad(KSSym, 0, HalfSpacing[i], args=(r[i],), epsabs=0, epsrel=1e-13)
        # K_P[i,i], _ = quad(Kernel, rHalf[i], rHalf[i+1], args=(r[i],), points=[r[i]], epsabs=1e-14, epsrel=1e-12)
        # K_S[i,i], _ = quad(KS, rHalf[i], rHalf[i+1], args=(r[i], r[i]), points=[r[i]], epsabs=1e-14, epsrel=1e-12)
    return K_P, K_S


def ConstructBandedMatrix():
    AB = np.zeros((3, Nr))
    FluxCoefficientMap = FluxCoefficientMinusHalf(np.arange(1, Nr)) / dr # Calculates the half-cell index matrix, from a matrix of indices.
    
    AB[0, 1:] = FluxCoefficientMap * FVMMultiplier[:-1]
    # Boundary conditions: q_{-1/2} = 0 - no pressure gradient along the central line (symmetry).
    AB[1, 0] = -FluxCoefficientMap[0] * FVMMultiplier[0]
    AB[1, 1:-1] = -(FluxCoefficientMap[:-1] + FluxCoefficientMap[1:]) * FVMMultiplier[1:-1]
    # Boundary conditions: q_{n + 1/2} = 0. We then enforce p_N = -p_{N-1} s.t the pressure at the edge of the final cell is 0.
    # To do this, we must interpolate h_N to h_{N+1/2} = h[N] + 0.5*(h[N] - h[N-1]), or h[N] + (h[N] - h[N-1/2]). 
    hRightEdge = 2 * h[-1] - hIndexMinusHalf(-1)
    AB[1, -1] = -(FluxCoefficientMap[-1] + (2.0 * (hRightEdge**3 * rHalf[-1] / CellWidth[-1]))) * FVMMultiplier[-1]
    AB[2, :-1] = FluxCoefficientMap * FVMMultiplier[1:]
    # # Sanity Check: compare against old InitMatrix Function.
    # for i in range(1, Nr):
    #     if not np.isclose(AB[0, i], InitMatrix(i - 1, i)):
    #         print("Ahhhh")
    # for i in range(Nr - 1):
    #         if not np.isclose(AB[2, i], InitMatrix(i + 1, i)):
    #             print("Ahhhh")
    # for i in range(Nr):
    #     if not np.isclose(AB[1, i], InitMatrix(i, i)):
    #         print("Ahhhh")
    return AB

def hIndexMinusHalf(i): # Uses a level design to interpolate h to the edges. This should all be CellWidth / 2 but they all cancel out :)
    hMinusInterp = h[i - 1] * CellWidth[i]
    hPlusInterp = h[i] * CellWidth[i - 1]
    return (hMinusInterp + hPlusInterp) / (CellWidth[i - 1] + CellWidth[i])
def FluxCoefficientMinusHalf(i):
    # 0.5 * (h[i - 1]**3 + h[i]**3)???
    return hIndexMinusHalf(i)**3 * rHalf[i]


def MeshWeighFunctionAsymptote(r, r_kink): #r_0 is the location of the pressure asymptote (where the droplet touches the surface).
    return np.exp(-2.0 * r) + 2.0 * np.exp(-(20.0 * (r - r_kink))**2) #TODO: Replace 2.0 with 10.0 - 20.0 when we find out exactly where the asymptote is!!
def MeshWeighFunctionSmooth(r): # Smooth decaying function for when adding surface tension (but doesn't decay quite as much: capillary wave effects are everywhere!)
    return np.exp(-1.5 * r) + 0.3 # Good balance of far-field pressure effects, whilst not clustering too tightly (capillary effects make dt tiny)



#! ~~~~~~~~~~~~~~~~~~~~ PROGRAM SETTINGS ~~~~~~~~~~~~~~~~~~~~
# (Relative) file path to retieve data from. Set to '' for full simulation mode.
SAVEFILE = '' #'SimulationResults18122026-004242,Nr=1000,Nt=100000,Config=JS-ST' #'SimulationResults17122026-205455,Nr=2000,Nt=4000,Config=Water'
SAVESIMULATION = False
SimulationConfig = "Water-ST" # ["Water", "Water-ST", "JS", "JS-ST"]
PlottingConfig = "Graphs" # ["Evolution", "Graphs", "All"]
CustomGridMesh = True
GlobalSpeedupMultiplier = 25 # Make sure to increase this for larger NtMin, especially when saving simulations! :O
tBar0 = -8.0
rMax = 1.0 #TODO: should I make rMax = 1.5 (previously 1), to match drop_scale.png???
#! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


#* Batch Manager Script: Creates configurable parameters from script, then overrides config settings.
_p = argparse.ArgumentParser(add_help=False)
_p.add_argument("--config", type=str, default=None)
_p.add_argument("--nr", type=int, default=None)
_p.add_argument("--nt", type=int, default=None)
_p.add_argument("--custom-mesh", type=int, choices=[0, 1], default=None)
_p.add_argument("--no-adaptive-dt", action="store_true")
_p.add_argument("--out", type=str, default=None)
_p.add_argument("--kernel-cache", type=str, default=None)
_p.add_argument("--st", type=float, default=None)
_p.add_argument("--tbar-end", type=float, default=None)
_p.add_argument("--touchdown-ratio", type=float, default=1e-3)
BATCH_Args, _ = _p.parse_known_args()
if BATCH_Args.config is not None: SimulationConfig = BATCH_Args.config
if BATCH_Args.out: SAVEFILE = ""; SAVESIMULATION = False
#* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


#! ~~~~~~~~~~~~~~~~~~~~ Stokes Number Config ~~~~~~~~~~~~~~~~~~~~
if SimulationConfig.startswith("Water"):
    # Sets up water-like configuration into a non-dimensionless constant. Afer this, we can remove all dimensions from further points.
    rho = 1e3
    R = 5e-4
    U = 1.0
    mu_g = 1.8e-5
    mu_l = 1e-3
    m = 1.0 # rho * np.pi * R**3 * 4/3
    sigma = 72.8e-3 # Surface tension of water.
    
    ScalingFactor = 1.0
    St = ScalingFactor * rho * R * U / mu_g
    We = rho * U**2 * R / sigma
    # Re = rho * U * R / mu_l #? Is this mu_g or mu_l?

elif SimulationConfig.startswith("JS"):
    # Sets up configuration to match JS results. Again, produces non-dimensional results.
    St = 1e4 #0.35e4 for best results.
    We = 3
#! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

else:
    raise SystemExit("Invalid Simulation Configuration.")

#* Batch Manager Script: Overwrites St settings for this specific entry in the bulk testing.
if BATCH_Args.st is not None: St = BATCH_Args.st
#* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


HPTimeScalingFactor = np.cbrt(2) * St**(-2/3) # Multiplying time by this turns it from HP time to R/W time.
#TODO: changing h_0 has massive variance! :(
h_0 = abs(tBar0) * HPTimeScalingFactor # R-scaled HP. # 4e-2 # h_0 << R for weak parabolic effect. Note: HP has t = -8, corresponding to h_0 = 0.01098925673
TouchdownTime = h_0 / 1.0 # Non-dimensional, in R/W units.

#! ~~~~~~~~~~~~~~~~~~~~ Discretisation Config ~~~~~~~~~~~~~~~~~~~~
if SimulationConfig.endswith("-ST"):
    AddSurfaceTension = True
    Nr = 4096
    NtMin = 32000
    tEnd = TouchdownTime + 6.1 * HPTimeScalingFactor # Must reach overturning area at t=0.49, in OUR coordinates. 40.5 or 181.5.
else:
    AddSurfaceTension = False
    Nr = 1024
    NtMin = 8000
    tEnd = TouchdownTime + 15.1 * HPTimeScalingFactor # Must reach HP comparison figure results. 6.1
#! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    
#* Batch Manager Script: Overwrites mesh settings for this specific entry in the bulk testing.
if BATCH_Args.nr is not None: Nr = BATCH_Args.nr
if BATCH_Args.nt is not None: NtMin = BATCH_Args.nt
if BATCH_Args.custom_mesh is not None: CustomGridMesh = bool(BATCH_Args.custom_mesh)
if BATCH_Args.tbar_end is not None: tEnd = TouchdownTime + BATCH_Args.tbar_end * HPTimeScalingFactor
#* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

print(f"Simulation Configured! Config:  Explicit ({SimulationConfig}), Mesh Resolution: {Nr}, Custom Mesh: {CustomGridMesh}, Total Simulated Time: {tEnd:.4f} (R/W).")
print(f"                       Params:  Stokes Number: {St:.2e}, Weber Number: {f'{We:.2e}' if AddSurfaceTension else '∞'}.")



# Use the equidistribution principle to distribute CellWidth, using CellWidthWeightingFunction(r) for r from 0 to 1.
# Get a really good mesh of the CellWidthWeightingFunction function, rho(r).
if CustomGridMesh:
    rFine = np.linspace(0, 1, (Nr * 100) + 1)
    if AddSurfaceTension:
        CellMeshrho = cumulative_trapezoid(MeshWeighFunctionSmooth(rFine * rMax), rFine, initial=0.0)
    else:
        # The pressure kink will form - asymptote: cluster all the points around this.
        # The pre-factor comes from matching the characteristic scaling St**(-1/3) with the experimentally derived 
        # r_kink^water = 0.18075432. I claim that this is the constant, and allows for rescaling for any St.
        # Multiply by 0.9 as we approach from lower times - make sure we can still resolve it!
        r_kink = 5.474188643 * St**(-1/3) * 0.9
        CellMeshrho = cumulative_trapezoid(MeshWeighFunctionAsymptote(rFine * rMax, r_kink), rFine, initial=0.0)
    CellMeshrho /= CellMeshrho[-1] # Normalises the mesh density function.
    rHalf = np.interp(np.linspace(0, 1, Nr + 1), CellMeshrho, rFine) * rMax
else:
    rHalf = np.linspace(0, rMax, Nr + 1)
CellWidth = np.diff(rHalf) # The width of each cell.

r = rHalf[:-1] + CellWidth / 2 # Size Nr, the cell centers
dr = np.diff(r) # The distance from the centre of each cell to the next.
dpdr = np.zeros(Nr + 1) # dp/dr, held at cell edges.
FVMMultiplier = St / (12.0 * r * CellWidth)

h = h_0 + 0.5 * r**2 #TODO: HP uses h_0 + r**2, I use h_0 + 0.5 * r**2?
dhdt = np.full(Nr, -1.0)
d2hdt2 = np.zeros(Nr)

hFlux = np.zeros(Nr + 1)
p_l = np.zeros(Nr)

fPrime = np.zeros(Nr)
gPrime = np.zeros(Nr)

t = 0
dt0 = (tEnd / NtMin)
dt_cap = 0.5 * (2.0 * np.sqrt(We * (np.min(CellWidth) / np.pi)**3)) # Capillary wave ahhhhhh????????
#TODO: multiplied by 0.5 for safety: had issues where the fastest resolved capillary wave slams into the outer boundary, spiking pressure and then bad.
if AddSurfaceTension: dt0 = min(dt0, dt_cap)
accumulated_dt = 0.0

hResults = []
pResults = []
tResults = []
dtResults = []
EXITCode = 0 # 0 for all good, 1 for exit early due to droplet touching solid.
     
if SAVEFILE == "":           
    #* Batch Manager Script: Creates and attempts to retrieve known cache for ConstructKernel (reuses data across a sweep of Nt at fixed Nr).
    _kfile = os.path.join(BATCH_Args.kernel_cache, f"K_Nr={Nr}_Custom={int(CustomGridMesh)}_St={St:.4e}_ST={int(AddSurfaceTension)}.npz") if BATCH_Args.kernel_cache else None
    if _kfile and os.path.exists(_kfile):
        _kd = np.load(_kfile); K_P, K_S = _kd["K_P"], _kd["K_S"]
        KernelRuntime = 0
        print(f"Precomputed Kernel Data from Available Cache!")
    #* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    else: # Unable to find cache data for kernel - make and store.
        st = time.time()
        K_P, K_S = ConstructKernel()
        if _kfile:
            os.makedirs(BATCH_Args.kernel_cache, exist_ok=True)
            np.savez(_kfile, K_P=K_P, K_S=K_S)    
        KernelRuntime = time.time() - st
        print(f"Precomputed Kernel Data in {KernelRuntime:.2f}s!")


    IterationCounter = 0
    st = time.time()
    with tqdm(total=tEnd, desc="Running Lubrication + Boundary Integral Time Iteration", bar_format="{l_bar}{bar}| {n:.4f}/{total:.4f} R/W [{elapsed}<{remaining}]") as pbar:
        
        #* Batch Manager Script: creates storage for specific timesteps, for comparison.
        BATCH_TargetTimeValues = np.arange(-6.0, 7.0, 1.0)
        BATCH_TargetTimes = TouchdownTime + BATCH_TargetTimeValues * HPTimeScalingFactor
        BATCH_TrackedBucketCount = 0
        BATCH_TrackedhBucket = np.full((len(BATCH_TargetTimeValues), Nr), np.nan)
        BATCH_TrackedpBucket = np.full((len(BATCH_TargetTimeValues), Nr), np.nan)
        #* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        
        while t < tEnd:
            # Lubrication Method.
            AB = ConstructBandedMatrix()
            p = solve_banded((1, 1), AB, dhdt, check_finite=False)
            
            #* Batch Manager Script: stores h and p results in the relevant bucket, if we have a timestep match.
            if BATCH_Args.out and BATCH_TrackedBucketCount < len(BATCH_TargetTimes) and abs(t - BATCH_TargetTimes[BATCH_TrackedBucketCount]) <= 1e-13 * max(1.0, tEnd):
                BATCH_TrackedhBucket[BATCH_TrackedBucketCount], BATCH_TrackedpBucket[BATCH_TrackedBucketCount] = h.copy(), p.copy()
                BATCH_TrackedBucketCount += 1
            #* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            
            p_l = p.copy() # Uses Bernoulli to equate p_l = p_g.
            if AddSurfaceTension:
                # To add surface tension, we consider p_l = p_g + kappa/We, where
                # kappa = (1/r) d/dr (r dh/dr), and We is the Weber number.
                hFlux[0] = 0 # Boundary condition: no flux at r = 0.
                hFlux[1:-1] = rHalf[1:-1] * (np.diff(h) / dr)
                hFlux[-1] = rHalf[-1]**2 # Boundary condition: no flux at r = 0.
                p_l += ((1 / r) * (np.diff(hFlux) / CellWidth) - 2.0) / We

            # Calculates dp/dr (note: why can't we just embed this inside the matrix construction? Van der Walls??).
            # Boundary conditions (as in InitMatrix: no-flux at r = 0, p(r=N) = 0).
            dpdr[0] = 0.0 
            dpdr[1:-1] = np.diff(p_l) / dr #? This only works if the cell size doesn't change much??
            dpdr[-1] = -2 * p_l[-1] / CellWidth[-1] #TODO: should be p???
            
            # Plugs into Boundary Integral. #TODO: verify this :).
            f = rHalf * dpdr
            fPrime = (f[:-1] - f[1:]) / CellWidth
            gPrime = (dpdr[:-1] - dpdr[1:]) / CellWidth
            d2hdt2 = (np.dot(K_P, fPrime) + 2 * np.dot(K_S, gPrime))
            
            # # a = v/t. If the drop begins to accelerate
            # Max1ccel = np.max(np.abs(d2hdt2))
            # if Max1ccel > 1e-12:
            #     Acceldt = np.max(np.abs(dhdt)) / Max1ccel
            #     dt = min(dt, Acceldt * 0.1)
            
            imin = int(np.argmin(h))
            r_kink = max(r[imin], 0.1)
            dt_lub = 0.15 * St * (h[imin] ** 3) / r_kink
            
            dt_h = 0.01 * np.min(np.where(dhdt < 0, h / np.maximum(-dhdt, 1e-300), np.inf))
            Maxaccel = np.max(np.abs(d2hdt2))
            dt_u = 0.01 * np.max(np.abs(dhdt)) / Maxaccel if Maxaccel > 1e-12 else np.inf
            dt = min(dt0, dt_h, dt_u, dt_lub, tEnd - t) # Prevents overshooting the final step.
            
            #* Batch Manager Script: overwrites timestep if we are forcing a static timestep, or are requiring specific t value outputs.
            if BATCH_Args.no_adaptive_dt:
                dt = min(dt0, tEnd - t)
            dt_raw = dt
            if BATCH_Args.out and BATCH_TrackedBucketCount < len(BATCH_TargetTimes) and t + dt >= BATCH_TargetTimes[BATCH_TrackedBucketCount] > t:
                dt = BATCH_TargetTimes[BATCH_TrackedBucketCount] - t
            #* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            accumulated_dt += dt
            
            # Saves results for the p[t = n] and h[t = n] update, so that they can be outputted. Note that we make everything symmetric also! :)
            if (not BATCH_Args.out) and (IterationCounter % GlobalSpeedupMultiplier == 0) or (t + dt >= tEnd):
                hResults.append(np.concatenate((h[::-1], h)))
                pResults.append(np.concatenate((p[::-1], p))) #TODO: Do I also store p_l? Compare this against HP and James!!
                dtResults.append(dt)
                tResults.append(t)
                pbar.update(accumulated_dt)
                accumulated_dt = 0.0
            
            # Calculates h[t = n+1]
            #TODO: yeah make this loads better pls :)
            dhdt += d2hdt2 * dt
            h += dhdt * dt
            t += dt
            
            IterationCounter += 1
            if np.min(h) < h_0 * BATCH_Args.touchdown_ratio:
                EXITCode = 1
                pbar.update(accumulated_dt)
                break
            # if IterationCounter >= 500000:
            #     EXITCode = 2
            #     pbar.update(accumulated_dt)
            #     break
            if dt_raw <= 1e-12 and abs(t - tEnd) > 1e-12:
                EXITCode = 3
                pbar.update(accumulated_dt)
                break
            if stop_requested:
                EXITCode = 4
                pbar.update(accumulated_dt)
                break
        
    ft = time.time()
    
    #* Batch Manager Script: saves all results so the batch script can retrieve, then exit early so we don't plot everything.
    if BATCH_Args.out:
        os.makedirs(os.path.dirname(BATCH_Args.out) or ".", exist_ok=True)
        np.savez_compressed(BATCH_Args.out, r=r, t_bars=BATCH_TargetTimeValues, h=BATCH_TrackedhBucket, p=BATCH_TrackedpBucket,
                            h_final=h, p_final=p, t_final=t, TouchdownTime=TouchdownTime, exit_code=EXITCode, St=St, Nr=Nr, NtMin=NtMin,
                            CustomGridMesh=CustomGridMesh, n_steps=IterationCounter, kernel_time=KernelRuntime, loop_time=ft - st )
        raise SystemExit(0) # Error code of success.
    #* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    
    match EXITCode:
        case 0: print(f"Simulation Completed Normally, Reaching a Maximum Droplet Time of ({tEnd:.2f}).")
        case 1: print("Simulation Exited Early Due to Droplet Touching Solid.")
        case 2: print(f"Simulation Exited Early as the Maximum Iteration Counter ({IterationCounter}) was Reached.")
        case 3: print(f"Simulation Exited Early as the Timestep ({dt:.2e}) was Too Low to Make Progress.")
        case 4: print(f"Simulation Exited Early: User Input.")
            
    print(f"Simulation Completed in {ft - st:.2f}s! Simulation Time: {tResults[-1]:.4f}")

    # Saves data to a new file.
    rPlot = np.concatenate((-r[::-1], r))
    hResults, pResults, tResults, dtResults = np.array(hResults), np.array(pResults), np.array(tResults), np.array(dtResults)
    if SAVESIMULATION:
        NewSaveFile = f'SimulationResults{datetime.datetime.now().strftime("%d%m%Y-%H%M%S")},Nr={Nr},Nt={NtMin},Config={SimulationConfig}.npz'
        np.savez_compressed('./Programming & Visualisations/SavedSimulations/' + NewSaveFile, rPlot=rPlot, hResults=hResults, pResults=pResults, tResults=tResults, dtResults=dtResults)
        print(f"Successfully Saved Simulation Results into file: {NewSaveFile}")
    
    if not AddSurfaceTension: print(f"Predicted Pressure Asymptote at r = {rPlot[np.where(pResults[-1] == np.max(pResults[-1]))[-1]]}.")

else: # Retrieve data from save file.
    SaveData = np.load(f'./Programming & Visualisations/SavedSimulations/{SAVEFILE}.npz')
    rPlot = SaveData['rPlot']
    hResults = SaveData['hResults']
    pResults = SaveData['pResults']
    tResults = SaveData['tResults']
    dtResults = SaveData['dtResults']
    print(f"Successfully Loaded Simulation Results from file: {SAVEFILE}.npz")
        
        

#TODO: research analytical solution, check dt conditions, study St^1/3 scaling and put on graph
#? Notes from Gemini about things to improve:
#? 1) H&P use implicit finite-difference discretization with backward Euler on a much coarser grid than mine - is that why my corners are much rougher? Is mine better??
#? 2) Relacing Implicit Euler with RK4 doesn't actually help much. But switching to this, plus a stricter h^3_min aware timestep should stop stiffness near touchdown.
#? 3) My peaks are approx 5% bigger than H&P consistently... what's going on? Am I not getting the right data or conditions from the paper?
#?

#? see if I can find the exact stoke's number, interface drop speed, etc etc.
#? check with James and TD results with surface tension on.
#? check papers on capillary waves and overturning like in the other papers.
#? consolidate code to have multiple add-ons.
#? plot square grid and see how close we are to toppling over: to what extent does our strange scheme of single-valued functions resist as the gradient goes to infinity, and overshoots, and it's this which gives the capillary wave motion.
#? Implicit vs semi-implicit vs explicit schemes?
#? Possibly migrate code to lots of subproblems, and then launch a graphing suite: make a full module, accept all data, etc.
#? Make more plots for evolution of system over time, with lots of sample points and steps.

# AI thoughts on why my results differ from JS and HP:
# Vs. JS (0.57): JS solves the full nonlinear spherical drop at St = 1e4, finite sphere curvature, and cutting off the film at hbar = 18.4,
# which slightly softens the rebound and pressure peak compared to the linearised infinite half-space.
# Vs. HP (2010) (0.47): HP's 2010 implicit backward-Euler / coarser-grid solver (and sensitivity to release height—starting at tBar_0 = -16 drops
# p_max from 0.665 to 0.569!) yields a noticeably blunter peak at tBar = -6.






# plotting time yay :D
Plot.LoadParams(St, We, Nr, h_0, TouchdownTime, CellWidth, rMax)
Plot.LoadData(rPlot, hResults, pResults, tResults, dtResults)

if PlottingConfig in ["Evolution", "All"]:
    Plot.PlotInterfaceEvolution()   
     
if PlottingConfig in ["Graphs", "All"]:
    if SimulationConfig.startswith("JS"):
        Plot.PlotHicksPurvisFigure3(True, "YesSurfaceTension" if AddSurfaceTension else "NoSurfaceTension", AddSurfaceTension)
    else:
        Plot.PlotHicksPurvisFigure3(True, "None", AddSurfaceTension)
    if AddSurfaceTension:
        Plot.PlotIntermediate()
        Plot.PlotOverturning()
        Plot.PlotOverturning(True)

if PlottingConfig not in ["Evolution", "Graphs", "All"]: raise SystemExit("Invalid Plotting Configuration.")