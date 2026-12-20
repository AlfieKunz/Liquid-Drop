import os
import sys
import time
import subprocess
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.lines import Line2D
from scipy.interpolate import CubicSpline
from scipy.integrate import trapezoid
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

# ==================== USER PARAMETERS ====================
SOLVER_SCRIPT = "Programming & Visualisations/Solver_Axi_Explicit.py"
SCRIPT_DIR = "Programming & Visualisations/Comparison Scripts/"
CACHE_DIR = SCRIPT_DIR + "ConvergenceCache"
KERNEL_CACHE = SCRIPT_DIR + "ConvergenceCache/Kernels"

SIMULATION_CONFIG = "JS"                        # "Water" or "JS" (no ST, as this really doesn't work well with Nt update)
CUSTOM_GRID_MESH = True                         # Toggle True / False on separate runs
USE_FIXED_DT = True                             # Single consistent dt mode for all runs

NR_REF = 4096                                   # Reference Nr (also fixed Nr for temporal sweep)
NT_REF = 32000                                  # Reference Nt (also fixed Nt for spatial sweep)
NR_SWEEP = [64, 128, 256, 512, 1024, 2048]      # Spatial sweep at fixed NT_REF
NT_SWEEP = [1000, 2000, 4000, 8000, 16000]      # Temporal sweep at fixed NR_REF

PIXEL_DPI = 600                                 # 100 = GUI window; 300 = print PNG
YLIM_H = (1e-6, 2e-1)                           # Standardised L2 y-limits for h_bar (top row)
YLIM_P = (1e-7, 2e-2)                           # Standardised L2 y-limits for p_bar (bottom row)
# =========================================================

if not os.path.exists(SOLVER_SCRIPT):
    raise FileNotFoundError(f"Could not find solver at: {SOLVER_SCRIPT}")


def case_path(nr, nt):
    tag = f"{SIMULATION_CONFIG}_Nr={nr}_Nt={nt}_Custom={int(CUSTOM_GRID_MESH)}_FixedDt={int(USE_FIXED_DT)}"
    return tag, os.path.join(CACHE_DIR, f"{tag}.npz")


def run_all_cases(jobs):
    """Run all unique (Nr, Nt) jobs with clean [k/M] progress and silenced solver output."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    unique_jobs = list(dict.fromkeys(jobs))
    total = len(unique_jobs)
    results = {}

    for idx, (nr, nt) in enumerate(unique_jobs, start=1):
        tag, out_path = case_path(nr, nt)
        if os.path.exists(out_path):
            print(f"[{idx}/{total}] Cached:  {tag}")
        else:
            cmd = [
                sys.executable, SOLVER_SCRIPT,
                "--config", SIMULATION_CONFIG,
                "--nr", str(nr), "--nt", str(nt),
                "--custom-mesh", str(int(CUSTOM_GRID_MESH)),
                "--out", out_path, "--kernel-cache", KERNEL_CACHE,
            ]
            if USE_FIXED_DT:
                cmd.append("--no-adaptive-dt")
            print(f"[{idx}/{total}] Running: {tag} ...", end=" ", flush=True)
            t0 = time.time()
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if res.returncode != 0:
                print("FAILED!")
                raise RuntimeError(f"Solver failed for {tag}:\n{res.stderr or res.stdout}")
            print(f"done ({time.time() - t0:.1f}s)")

        d = np.load(out_path)
        St = float(d["St"])
        results[(nr, nt)] = dict(
            Nr=int(d["Nr"]), Nt=int(d["NtMin"]), n_steps=int(d["n_steps"]),
            r=d["r"] / ((2.0 ** (2.0 / 3.0)) * (St ** (-1.0 / 3.0))),
            h=d["h"] / ((2.0 ** (1.0 / 3.0)) * (St ** (-2.0 / 3.0))),
            p=d["p"] / ((2.0 ** (1.0 / 3.0)) * (St ** (1.0 / 3.0))),
            t_bars=d["t_bars"],
            kernel_time=float(d["kernel_time"]), loop_time=float(d["loop_time"]),
        )
    return results


def compute_l2_errors(run, ref, field, r_max=5.0):
    """Continuous L2 error on r_bar in [0, r_max] for each t_bar, plus RMS L2."""
    mask = (ref["r"] >= 0.0) & (ref["r"] <= r_max)
    r_eval = ref["r"][mask]
    l2 = np.zeros(len(ref["t_bars"]))
    for k in range(len(ref["t_bars"])):
        err = CubicSpline(run["r"], run[field][k])(r_eval) - ref[field][k, mask]
        l2[k] = np.sqrt(trapezoid(err ** 2, r_eval))
    return l2, np.sqrt(np.mean(l2 ** 2))


def pixel_l2_threshold(field, dpi=100, r_max=5.0):
    ylim_span, ax_h = (10.0, 2.70) if field == "h" else (0.7, 2.88)
    return np.sqrt(r_max) * (ylim_span / (ax_h * dpi))


def _set_clean_log_xticks(ax, tick_vals):
    """Place evenly spaced integer ticks at the exact sweep points (no right-side crowding)."""
    ax.xaxis.set_major_locator(FixedLocator(tick_vals))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v))}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def plot_convergence_2x2(sp_runs, tm_runs, ref):
    t_bars = ref["t_bars"]
    colors = cm.viridis(np.linspace(0.05, 0.92, len(t_bars)))
    mesh_label = "CustomMesh" if CUSTOM_GRID_MESH else "UniformMesh"

    Nr_arr = np.array(NR_SWEEP, dtype=float)
    Nt_arr = np.array(NT_SWEEP, dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.0))
    fig.subplots_adjust(top=0.86, bottom=0.075, left=0.08, right=0.98, hspace=0.25, wspace=0.18)

    rows = [
        ("h", r"\bar{h}", YLIM_H, axes[0, 0], axes[0, 1]),
        ("p", r"\bar{p}", YLIM_P, axes[1, 0], axes[1, 1]),
    ]

    print(f"\n=== RMS L2 Convergence Fits: E_RMS ≈ C * N^(-a) ({SIMULATION_CONFIG}, {mesh_label}) ===")
    for field, sym, ylim, ax_sp, ax_tm in rows:
        px_l2 = pixel_l2_threshold(field, dpi=PIXEL_DPI)
        sp_l2, sp_rms = zip(*[compute_l2_errors(sp_runs[n], ref, field) for n in NR_SWEEP])
        tm_l2, tm_rms = zip(*[compute_l2_errors(tm_runs[n], ref, field) for n in NT_SWEEP])
        sp_l2, sp_rms = np.array(sp_l2), np.array(sp_rms)
        tm_l2, tm_rms = np.array(tm_l2), np.array(tm_rms)

        panels = [
            (ax_sp, Nr_arr, sp_l2, sp_rms, 2, "Spatial",  r"N_r", r"Spatial resolution $N_r$"),
            (ax_tm, Nt_arr, tm_l2, tm_rms, 1, "Temporal", r"N_t", r"Temporal resolution $N_t$"),
        ]
        for ax, x, errs, rms, order, kind, n_sym, xlabel in panels:
            if np.any(rms > 0):
                for k, col in enumerate(colors):
                    ax.loglog(x, errs[:, k], "o-", color=col, lw=1.4, ms=3.6, alpha=0.95)
                ax.loglog(x, rms, "s-", color="black", lw=1.6, ms=4.4, zorder=5)

                # Fit RMS curve to C * N^(-a) and print
                slope, log_c = np.polyfit(np.log(x), np.log(rms), 1)
                print(f"  {kind:<8} ({field}_bar):  E_RMS ≈ {np.exp(log_c):.3e} * {n_sym.replace('_', '')}^(-{-slope:.3f})")

                # Raised, bold dashed (---) reference slope above all colored curves
                y_ref = 1.65 * np.max(errs[0]) * (x / x[0]) ** (-order)
                ax.loglog(x, y_ref, "k--", lw=2.1, dashes=(5, 2.5), zorder=6, label=rf"$O({n_sym}^{{-{order}}})$")
            else:
                ax.set_xscale("log"); ax.set_yscale("log")
                ax.text(0.5, 0.5, "Zero difference", transform=ax.transAxes, ha="center", va="center")

            ax.axhline(px_l2, color="0.35", ls="-.", lw=1.3)
            ax.text(x[-1], px_l2 * 1.15, f"1 px @ {PIXEL_DPI} DPI ({px_l2:.1e})",
                    ha="right", va="bottom", fontsize=9.0, color="0.35")

            ax.set_ylim(*ylim)
            _set_clean_log_xticks(ax, x)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(rf"$L^2$ error in ${sym}$")
            ax.grid(True, which="both", alpha=0.25)
            ax.tick_params(direction="in", top=True, right=True)
            ax.legend(fontsize=10.0, loc="lower left")

    axes[0, 0].set_title(rf"Spatial Convergence (fixed $N_t={NT_REF}$, ref $N_r={NR_REF}$)", fontsize=11)
    axes[0, 1].set_title(rf"Temporal Convergence (fixed $N_r={NR_REF}$, ref $N_t={NT_REF}$)", fontsize=11)

    # Larger, spread-out top legend with a gap between t=6 and RMS L^2
    t_handles = [Line2D([0], [0], color=col, lw=2.2, marker="o", ms=4.5, label=f"{tv:g}") for col, tv in zip(colors, t_bars)]
    t_handles.append(Line2D([], [], linestyle="none", label="  "))
    t_handles.append(Line2D([0], [0], color="black", lw=1.8, marker="s", ms=5.0, label=r"RMS $L^2$"))
    fig.legend(
        handles=t_handles,
        title=rf"Dimensionless time $\bar{{t}}$  ({SIMULATION_CONFIG}, {mesh_label})",
        loc="upper center", ncol=len(t_handles), frameon=False,
        handlelength=1.4, handletextpad=0.4, columnspacing=1.0,
        fontsize=10.0, title_fontsize=11, bbox_to_anchor=(0.53, 0.972),
    )

    fig.savefig(os.path.join(SCRIPT_DIR, f"Convergence_{SIMULATION_CONFIG}_{mesh_label}.pdf"), bbox_inches="tight")


def plot_complexity(sp_runs, tm_runs, ref):
    mesh_label = "CustomMesh" if CUSTOM_GRID_MESH else "UniformMesh"
    all_sp = [sp_runs[n] for n in NR_SWEEP] + [ref]
    all_tm = [tm_runs[n] for n in NT_SWEEP] + [ref]

    Nr_all = np.array([r["Nr"] for r in all_sp], dtype=float)
    t_loop_sp = np.array([r["loop_time"] for r in all_sp])
    t_kern_sp = np.array([r["kernel_time"] for r in all_sp])

    Nt_all = np.array([r["n_steps"] for r in all_tm], dtype=float)
    t_loop_tm = np.array([r["loop_time"] for r in all_tm])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), constrained_layout=True)

    print(f"\n=== Runtime Complexity Fits: T ≈ C * N^(p) ({SIMULATION_CONFIG}, {mesh_label}) ===")

    # Spatial: fit main loop
    p_loop, log_c_loop = np.polyfit(np.log(Nr_all), np.log(t_loop_sp), 1)
    c_loop = np.exp(log_c_loop)
    print(f"  Spatial main loop:   T ≈ {c_loop:.3e} * Nr^({p_loop:.3f})")
    ax1.loglog(Nr_all, t_loop_sp, "o-", color="tab:blue", lw=2.0, alpha=0.85, label="Main loop")
    ax1.loglog(Nr_all, c_loop * Nr_all ** p_loop, "k--", lw=1.8, dashes=(5, 2.5),
               label=rf"Loop fit: $O(N_r^{{{p_loop:.2f}}})$")

    # Spatial: fit kernel build (red)
    pos = t_kern_sp > 0
    if np.count_nonzero(pos) >= 2:
        Nr_k, tk = Nr_all[pos], t_kern_sp[pos]
        p_kern, log_c_kern = np.polyfit(np.log(Nr_k), np.log(tk), 1)
        c_kern = np.exp(log_c_kern)
        print(f"  Spatial kernel:      T ≈ {c_kern:.3e} * Nr^({p_kern:.3f})")
        ax1.loglog(Nr_k, tk, "s-", color="tab:red", lw=2.0, alpha=0.85, label="Kernel build")
        ax1.loglog(Nr_k, c_kern * Nr_k ** p_kern, "k-.", lw=1.8,
                   label=rf"Kernel fit: $O(N_r^{{{p_kern:.2f}}})$")
    elif np.any(pos):
        ax1.loglog(Nr_all[pos], t_kern_sp[pos], "s", color="tab:red", label="Kernel build")

    _set_clean_log_xticks(ax1, Nr_all)
    ax1.set_xlabel(r"$N_r$"); ax1.set_ylabel("Wall-clock time (s)")
    ax1.set_title(rf"Spatial Runtime Complexity (fixed $N_t={NT_REF}$)")
    ax1.grid(True, which="both", alpha=0.25); ax1.legend(fontsize=9)

    # Temporal: fit main loop
    if len(np.unique(Nt_all)) > 1:
        p_tm, log_c_tm = np.polyfit(np.log(Nt_all), np.log(t_loop_tm), 1)
        c_tm = np.exp(log_c_tm)
        print(f"  Temporal main loop:  T ≈ {c_tm:.3e} * Nt^({p_tm:.3f})")
        ax2.loglog(Nt_all, t_loop_tm, "o-", color="tab:blue", lw=2.0, alpha=0.85, label="Main loop")
        ax2.loglog(Nt_all, c_tm * Nt_all ** p_tm, "k--", lw=1.8, dashes=(5, 2.5),
                   label=rf"Loop fit: $O(N_t^{{{p_tm:.2f}}})$")
        _set_clean_log_xticks(ax2, Nt_all)
    ax2.set_xlabel(r"Actual timesteps $N_{\mathrm{steps}}$"); ax2.set_ylabel("Wall-clock time (s)")
    ax2.set_title(rf"Temporal Runtime Complexity (fixed $N_r={NR_REF}$)")
    ax2.grid(True, which="both", alpha=0.25); ax2.legend(fontsize=9)

    for ax in (ax1, ax2):
        ax.tick_params(direction="in", top=True, right=True)
    fig.savefig(os.path.join(SCRIPT_DIR, f"Runtime_Complexity_{SIMULATION_CONFIG}_{mesh_label}.pdf"), bbox_inches="tight")


if __name__ == "__main__":
    jobs = [(NR_REF, NT_REF)] + [(n, NT_REF) for n in NR_SWEEP] + [(NR_REF, n) for n in NT_SWEEP]
    all_res = run_all_cases(jobs)

    ref = all_res[(NR_REF, NT_REF)]
    sp_runs = {n: all_res[(n, NT_REF)] for n in NR_SWEEP}
    tm_runs = {n: all_res[(NR_REF, n)] for n in NT_SWEEP}

    plot_convergence_2x2(sp_runs, tm_runs, ref)
    plot_complexity(sp_runs, tm_runs, ref)
    plt.show()