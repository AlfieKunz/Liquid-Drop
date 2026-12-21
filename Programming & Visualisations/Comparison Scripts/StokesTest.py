import os
import sys
import time
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

# ==================== USER PARAMETERS ====================
SOLVER_SCRIPT = "Programming & Visualisations/Solver_Axi_Explicit.py"
SCRIPT_DIR = "Programming & Visualisations/Comparison Scripts/"
CACHE_DIR = SCRIPT_DIR + "ConvergenceCache"
KERNEL_CACHE = SCRIPT_DIR + "ConvergenceCache/Kernels"

ST_SWEEP = np.geomspace(3e3, 3e5, 16)    # Stokes numbers (keep >= ~2e3 so inner region fits rMax=1)
NR = 1500                                # Fixed Nr
NT = 32000                               # Fixed NtMin (dynamic dt active!)
CUSTOM_GRID_MESH = True
TBAR_END = 15.0                         # Large enough to guarantee touchdown before tEnd
TOUCHDOWN_RATIO = 1e-2                  # h_min / h_0 touchdown cutoff (try 1e-3 if runtime allows)
# =========================================================


def run_stokes(st_val, idx, total):
    os.makedirs(CACHE_DIR, exist_ok=True)
    tag = f"St={st_val:.4e}_Nr={NR}_Nt={NT}_Custom={int(CUSTOM_GRID_MESH)}_td={TOUCHDOWN_RATIO:.0e}"
    out_path = os.path.join(CACHE_DIR, f"{tag}.npz")
    if os.path.exists(out_path):
        print(f"[{idx}/{total}] Cached:  {tag}")
    else:
        cmd = [
            sys.executable, SOLVER_SCRIPT,
            "--config", "JS",
            "--st", f"{st_val:.8e}",
            "--nr", str(NR), "--nt", str(NT),
            "--custom-mesh", str(int(CUSTOM_GRID_MESH)),
            "--tbar-end", str(TBAR_END),
            "--touchdown-ratio", str(TOUCHDOWN_RATIO),
            "--out", out_path, "--kernel-cache", KERNEL_CACHE,
        ]
        print(f"[{idx}/{total}] Running: {tag} ...", end=" ", flush=True)
        t0 = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            print("FAILED!")
            raise RuntimeError(f"Solver failed for {tag}:\n{res.stderr or res.stdout}")
        print(f"done ({time.time() - t0:.1f}s)")

    d = np.load(out_path)
    r, h, p = d["r"], d["h_final"], d["p_final"]

    # Sub-cell refinement of h_min location via CubicSpline
    i_h = int(np.argmin(h))
    lo, hi = max(0, i_h - 5), min(len(r) - 1, i_h + 5)

    r_fine_h = np.linspace(r[lo], r[hi], 2000)
    r_ring_h = float(r_fine_h[np.argmin(CubicSpline(r, h)(r_fine_h))])

    return dict(
        St=float(d["St"]),
        r_ring_h=r_ring_h,
        exit_code=int(d["exit_code"]),
        n_steps=int(d["n_steps"]),
    )


if __name__ == "__main__":
    results = [run_stokes(st, i + 1, len(ST_SWEEP)) for i, st in enumerate(ST_SWEEP)]

    St = np.array([x["St"] for x in results])
    r_h = np.array([x["r_ring_h"] for x in results])

    # Free power-law slope + single best-fit constant C for r_ring = C * St^(-1/3)
    slope_rh, _ = np.polyfit(np.log(St), np.log(r_h), 1)
    C_fit = float(np.exp(np.mean(np.log(r_h * (St ** (1.0 / 3.0))))))
    r_rescaled = r_h / C_fit                      # Shifted down by constant 1/C_fit onto St^(-1/3)
    st_line = np.geomspace(St[0], St[-1], 200)
    o_curve = st_line ** (-1.0 / 3.0)             # Bare St^(-1/3) curve (prefactor = 1)
    max_dev_pct = 100.0 * np.max(np.abs(r_rescaled / (St ** (-1.0 / 3.0)) - 1.0))

    # Print summary table
    print("\n=== Stokes Number Scaling Results ===")
    print(f"{'St':>10} | {'Exit':>4} | {'Steps':>7} | {'r_ring(h)':>10} | {'r_h*St^1/3':>10}")
    for x in results:
        print(f"{x['St']:10.2e} | {x['exit_code']:4d} | {x['n_steps']:7d} | "
              f"{x['r_ring_h']:10.5f} | {x['r_ring_h'] * (x['St'] ** (1.0 / 3.0)):10.4f}")
    print(f"\nFitted scaling: r_ring(h) = {C_fit:.4f} * St^({slope_rh:.4f})  "
          f"(theory: -0.3333, max deviation from St^-1/3: {max_dev_pct:.4f}%)")

    fig, ax = plt.subplots(figsize=(6.8, 4.8), constrained_layout=True)

    # Vertical dotted connectors from each raw circle down to its rescaled cross
    for x_i, y_raw, y_res in zip(St, r_h, r_rescaled):
        ax.plot([x_i, x_i], [y_raw, y_res], ":", color="darkorange", lw=1.4, alpha=0.75, zorder=2)

    # Raw simulation (orange solid + circles)
    ax.loglog(St, r_h, "o-", color="darkorange", lw=1.8, ms=6, zorder=4,
              label=rf"Simulation $r_{{\mathrm{{ring}}}}$")

    # Exact St^(-1/3) curve (black dashed)
    ax.loglog(st_line, o_curve, "k--", lw=1.4, zorder=3, label=r"Theoretical $O(St^{-1/3})$")

    # Rescaled simulation points (orange crosses landing on St^(-1/3))
    # Rescaled simulation points (orange crosses landing on St^(-1/3))
    ax.loglog(St, r_rescaled, "x", color="darkorange", ms=7.5, mew=1.8, alpha=0.75, zorder=5,
              label=rf"Rescaled Simulation $r_{{\mathrm{{ring}}}}$" + r" (fit to $St^{-1/3}$)")

    # X-axis: clean half-decade ticks (3×10³, 10⁴, 3×10⁴, 10⁵, 3×10⁵)
    def _fmt_sci(v, _):
        if v <= 0:
            return ""
        exp = int(np.floor(np.log10(v) + 1e-12))
        mant = v / (10.0 ** exp)
        if np.isclose(mant, 1.0, rtol=1e-6):
            return rf"$10^{{{exp}}}$"
        return rf"${mant:g}\times 10^{{{exp}}}$"

    ax.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 3.0), numticks=15))
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_sci))  # or lambda v, _: f"{int(round(v)):,}" for plain integers
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2.0, 10.0), numticks=15))
    ax.xaxis.set_minor_formatter(NullFormatter())

    # Y-axis: plain decimal ticks (0.02, 0.04, 0.1, 0.2, 0.4), no scientific notation
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 4.0), numticks=15))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2.0, 10.0), numticks=15))
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.set_xlabel(r"Stokes Number $(St)$")
    ax.set_ylabel(r"Non-dimensional Dimple Radius $(r_{\mathrm{ring}} / R)$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=9, loc="upper right")
    ax.tick_params(which="both", direction="in", top=True, right=True)

    fig.savefig(os.path.join(SCRIPT_DIR, "Stokes_Scaling.pdf"), bbox_inches="tight")
    plt.show()