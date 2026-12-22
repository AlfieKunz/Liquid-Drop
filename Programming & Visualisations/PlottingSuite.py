import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LogNorm
from matplotlib.ticker import ScalarFormatter, LogLocator, StrMethodFormatter
from matplotlib import cm
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree
from scipy.interpolate import PchipInterpolator
from scipy.integrate import trapezoid

from Data.HPFig3ExtractedData import HPFig3aResults, HPFig3bResults
import Data.JSExtractedData as JSData






St = We = delta = Nr = h_0 = TouchdownTime = CellWidth = rMax = None
rPlot = hResults = pResults = tResults = dtResults = None
AllowedJSComparisonValues = ["None", "NoSurfaceTension", "YesSurfaceTension"]
SavedPlots = "./Programming & Visualisations/SavedSimulations/"

def LoadParams(St_in, We_in, Nr_in, h_0_in, TouchdownTime_in, CellWidth_in, rMax_in):
    global St, We, delta, Nr, h_0, TouchdownTime, CellWidth, rMax
    Nr = Nr_in
    h_0 = h_0_in
    St = St_in
    We = We_in
    delta = St ** (-1.0 / 3.0)
    TouchdownTime = TouchdownTime_in
    CellWidth = CellWidth_in
    rMax = rMax_in
    
def LoadData(rResults_in, hResults_in, pResults_in, tResults_in, dtResults_in):
    global rPlot, hResults, pResults, tResults, dtResults
    rPlot = rResults_in
    hResults = hResults_in
    pResults = pResults_in
    tResults = tResults_in
    dtResults = dtResults_in
    
def ScaleDataHP(OutputDebug = False, Mode = "HP"): # Mode = ["HP", "Intermediate"]
    # Converts our time domain to Hicks & Purvis time: shifts by TouchdownTime, and apply dimensions to the variables:
    # HP gives f = ~f * cbrt{2} / delta^2  ,  t = ~t * cbrt{2} / delta^2  ,  p = delta * cbrt{2} ~p  ,  x = cbrt{2}^2 x~ / delta           , where delta = cbrt{mu_g / mu_l Re}
    c2 = np.cbrt(2)
    half = len(rPlot) // 2
    rBar = rPlot[half:] / (c2**2 * delta)
    hBar = hResults[:, half:] / (c2 * delta**2)
    pBar = pResults[:, half:] * delta / c2
    tBar = (tResults - TouchdownTime) / (c2 * delta**2)
    tPlotValues = np.arange(-6, 7) if Mode == "HP" else np.array([6, 8, 10, 15, 20, 30, 40])
    if OutputDebug: print(f"Translated Time Domain: [{tBar[0]:.2f}, {tBar[-1]:.2f}]s. Expected: [{tPlotValues[0]:.2f}, {tPlotValues[-1]:.2f}]s")
    return (rBar, hBar, pBar, tBar, tPlotValues)

def ScaleDataJS(OutputDebug = False):
    half = len(rPlot) // 2
    rBar = rPlot[half:]
    hBar = hResults[:, half:]
    pBar = pResults[:, half:]
    tBar = tResults - TouchdownTime
    tPlotValues = [0.0, 0.1, 0.2, 0.3, 0.4, 0.49]
    if OutputDebug: print(f"Translated Time Domain: [{tBar[0]:.2f}, {tBar[-1]:.2f}]. Expected: [{tPlotValues[0]:.2f}, {tPlotValues[-1]:.2f}]s")
    return (rBar, hBar, pBar, tBar, tPlotValues)





def ComputeCurveErrors(x1, f1, x2, f2, xMax, fMax = None, OnlyCalculateLowerBranch=False):
    # Calculates the L2 and Linf norms between two datasets.
    x1, f1 = np.asarray(x1, dtype=float), np.asarray(f1, dtype=float)
    x2, f2 = np.asarray(x2, dtype=float), np.asarray(f2, dtype=float)
    
    FiniteMask = np.isfinite(x1) & np.isfinite(f1)
    x1, id = np.unique(x1[FiniteMask], return_index=True)
    f1 = f1[FiniteMask][id]
    FiniteMask = np.isfinite(x2) & np.isfinite(f2)
    x2, f2 = x2[FiniteMask], f2[FiniteMask]
    
    if OnlyCalculateLowerBranch:
        # Start from the bottom pole (smaller y) and stop before the drop curves back over the top
        if f2[0] > f2[-1]:
            x2, f2 = x2[::-1], f2[::-1]
        TurningPoint = np.flatnonzero(np.diff(x2) < 0)
        if len(TurningPoint) > 0: x2, f2 = x2[:TurningPoint[0] + 1], f2[:TurningPoint[0] + 1]
    x2, id = np.unique(x2, return_index=True)
    f2 = f2[id]
    if fMax is not None: x2, f2 = x2[f2 <= fMax], f2[f2 <= fMax]

    xLow = max(0.0, x1[0], x2[0])
    xHigh = min(xMax, x1[-1], x2[-1])
    if xHigh <= xLow or len(x2) < 2: return np.nan, np.nan
    xData = np.linspace(xLow, xHigh, 2000)
    Error = PchipInterpolator(x1, f1)(xData) - PchipInterpolator(x2, f2)(xData)
    return np.sqrt(trapezoid(Error ** 2, xData)), np.max(np.abs(Error)) #L2, Linf


def PrintNormTable(Title, Data, IncludePressure=True):
    Header = f"{'Metric':<9} | " + " | ".join(f"{t:>9g}" for t in [r[0] for r in Data]) + f" | {'RMS L2':>9}"
    TitleString = f"\n~~~~~~~~~~ Normed Differences of Simulation vs {Title} ~~~~~~~~~~"
    print(TitleString)
    print(Header)
    print("-" * len(Header))

    def FormatRow(Tag, Data, RMSValue = None):
        cells = " | ".join(f"{v:>9.5f}" for v in Data)
        tail = f"{RMSValue:>9.5f}" if RMSValue is not None else f"{'-':>9}"
        print(f"{Tag:<8} | {cells} | {tail}")

    if IncludePressure:
        L2h, Linfh = [r[1] for r in Data], [r[2] for r in Data]
        L2p, Linfp = [r[3] for r in Data], [r[4] for r in Data]
        FormatRow("L2(h)",   L2h, np.sqrt(np.nanmean(np.square(L2h))))
        FormatRow("Linf(h)", Linfh)
        FormatRow("L2(p)",   L2p, np.sqrt(np.nanmean(np.square(L2p))))
        FormatRow("Linf(p)", Linfp)
    else:
        L2z, Linfz = [r[1] for r in Data], [r[2] for r in Data]
        FormatRow("L2(z/R)",   L2z, np.sqrt(np.nanmean(np.square(L2z))))
        FormatRow("Linf(z/R)", Linfz)
    print("~" * len(TitleString))










def PlotInterfaceEvolution(VideoLength = 15, fps = 25, ZoomFactor = 0.5):
    print("Plotting Interface Evolution...")
    hMax = hResults.max()
    pMiddlePlot = np.array([result[len(result) // 2] for result in pResults])
    pMaxPlot = np.array([np.max(result) for result in pResults])

    VisibleRegion = np.abs(rPlot) <= ZoomFactor * rMax
    # The rigid drop only exists until it hits the film. As the rigid film descends with velocity U = -1, this happens at t = h_0.
    RigidTime = tResults[tResults < h_0]
    Rigidp = lambda t, r: 3.0 / (St * (h_0 - t + 0.5 * r**2)**2)  #TODO: Analytic rigid-drop pressure: CHECK!!!!!
    Box = lambda colour: dict(boxstyle='round,pad=0.3', fc='white', ec=colour, alpha=0.85)
    fig, ax = plt.subplot_mosaic([['ax1', 'ax3'], ['ax1', 'axT'], ['ax2', 'ax4']], figsize=(12, 7.5), layout='constrained', gridspec_kw={'width_ratios': [1.35, 1], 'height_ratios': [1.3, 0.1, 1]})
    ax1, ax2, ax3, ax4, axT = map(ax.get, ('ax1', 'ax2', 'ax3', 'ax4', 'axT'))
    ax2.sharex(ax1); ax4.sharex(ax3)  # r shared down the left, t down the right


    # Top-Left: Live Interface Simulation.
    IMPlot = ax1.imshow(pResults[0][np.newaxis, :], extent=[rPlot[0], rPlot[-1], 0, hMax], aspect='auto', origin='lower',
                        cmap='plasma', norm=LogNorm(vmin=0.05, vmax=np.max(pResults)), interpolation='nearest')
    DropletXVertices = np.concatenate(([rPlot[0]], rPlot, [rPlot[-1]]))
    DropletXY = np.column_stack((DropletXVertices, np.concatenate(([hMax], hResults[0], [hMax])))) # Precomputation, for faster DrawUpdate.
    DropletMesh = ax1.fill(DropletXY[:, 0], DropletXY[:, 1], color='paleturquoise', zorder=2)[0]
    DropletBoundary, = ax1.plot(rPlot, hResults[0], color='dodgerblue', lw=2.5, zorder=3)

    cbar = fig.colorbar(IMPlot, ax=ax1, fraction=0.035, pad=-0.05)
    fig.colorbar(IMPlot, ax=ax2, fraction=0.035, pad=-0.05).ax.set_visible(False) # Places an identical colourbar on the second axis, such that the two figures align.
    # Makes the scale for the pressure heatmap logarithmic and global, so that we can visually see pressure updating.
    cbar.ax.yaxis.set_major_formatter(ScalarFormatter())
    cbar.ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))

    ax1.set_xlim(-ZoomFactor * rMax, ZoomFactor * rMax)
    ax1.set_ylim(0, np.max(hResults[0][VisibleRegion]) * 0.667)
    ax1.set_xlabel(r'Position ($r/R$)')
    ax1.set_ylabel(r'Dimensionless Height ($h/R$)')
    ax1.set_title('Droplet Interface Evolution')



    # Bottom-Left: Global Pressure Map (with analytic solution).
    PressureMap, = ax2.plot(rPlot, pResults[0], color='darkorange', lw=2.5, label='Simulation')
    RigidPressure, = ax2.plot(rPlot, Rigidp(tResults[0], rPlot), 'k--', lw=1.4, alpha=0.7, label='Rigid Interface')
    ax2Twin = ax2.twinx()
    CellWidthLine, = ax2Twin.plot(rPlot, 1 / (Nr * np.concatenate((CellWidth[::-1], CellWidth))), color='grey', ls=':', lw=1.4, alpha=0.6, label=r'Domain Cell Distribution $(1 / \Delta r)$')

    ax2.set_ylim(0, np.max(pResults) * 1.05)
    #ax2.set_xlim(-0.35, 0.35)
    ax2.set_xlabel(r'Position ($r/R$)')
    ax2.set_ylabel(r'Pressure ($p / \rho U^2$)')
    ax2Twin.set_ylabel(r'Cells per $N_r^{-1}$ Region')
    ax2.grid(True, alpha=0.3)
    lines = [PressureMap, RigidPressure, CellWidthLine]
    ax2.legend(lines, [l.get_label() for l in lines], loc='upper right', fontsize=8)
    ax2.set_title('Local Pressure Across the Interface')



    # Top-right: Profile evolution, and comparison to analytic solution. simulation vs analytic rigid-drop pressure
    ax3.axvline(h_0, color='grey', ls='-.', lw=1.5, label=r'Rigid Collapse ($t = h_0$)')
    ax3.semilogy(RigidTime, Rigidp(RigidTime, rPlot[len(rPlot) // 2]), 'k--', lw=1.5, label=r'$p_\text{rigid}(0, t)$')
    ax3.semilogy(tResults, pMiddlePlot, color='crimson', lw=2.2, label=r'$p(0, t)$')
    ax3.semilogy(tResults, pMaxPlot, color='royalblue', lw=1.6, alpha=0.85, label=r'$\max p(r, t)$')
    TRTracker = ax3.axvline(tResults[0], color='darkorange', ls='--', lw=1.5)
    TRMarker, = ax3.plot(tResults[0], pMiddlePlot[0], 'o', color='crimson', ms=6, zorder=4)
    TRLabel = ax3.text(0.04, 0.95, '', transform=ax3.transAxes, va='top', fontsize=8.5, bbox=Box('purple'))

    ax3.set_xlim(tResults[0], tResults[-1])
    ax3.set_xlabel(r'Time ($t\ U / R$)')
    ax3.set_ylim(min(pMaxPlot) * 0.5, max(pMaxPlot) * 2.0)
    ax3.set_ylabel(r'Pressure ($p / \rho U^2$)')
    ax3.yaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
    ax3.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax3.set_title('Evolution of Pressure')
    ax3.grid(True, which='both', alpha=0.3)
    ax3.legend(loc='lower right', fontsize=8)
    ax3.tick_params(labelbottom=True)



    # Bottom-right: Evolution of the time-step. Ignores the last step, as the implicit scheme automatically sets this to tEnd - t.
    ax4.semilogy(tResults[:-2], dtResults[:-2], color='teal', lw=2.0)
    BRTracker = ax4.axvline(tResults[0], color='darkorange', ls='--', lw=1.5)
    BRMarker, = ax4.plot(tResults[0], dtResults[0], 'o', color='teal', ms=6, zorder=4)
    BRLabel = ax4.text(0.04, 0.08, '', transform=ax4.transAxes, fontsize=9, bbox=Box('teal'))
    ax4.set_xlim(tResults[0], tResults[-2])
    ax4.set_xlabel(r'Time ($t U / R$)')
    ax4.set_ylim(min(dtResults) * 0.5, max(dtResults) * 2.0)
    ax4.set_ylabel(r'Timestep ($\Delta t$)')
    ax4.set_title(r'Evolution of Timestep $\Delta t$')
    ax4.grid(True, which='both', alpha=0.3)



    # Middle-right: linear time bar.
    TimeBar = axT.barh(0.5, 0, height=1, color='darkorange')[0]
    axT.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], facecolor='0.93')
    #axT.set_title(r"Linear Progression of Simulation time $t$")
    axT.set_xlabel(r"Linear Progression of Simulation time $t$")
    n_frames = min(len(hResults), max(2, int(VideoLength * fps)))
    Frames = np.linspace(0, len(hResults) - 1, n_frames, dtype=int)


    Artists = (IMPlot, DropletMesh, DropletBoundary, PressureMap, RigidPressure, BRTracker, BRMarker, BRLabel, TRTracker, TRMarker, TRLabel, TimeBar)
    def DrawFrame(frame):
        h_f, p_f, t_f = hResults[frame], pResults[frame], tResults[frame]
        IMPlot.set_data(p_f[np.newaxis, :])
        DropletXY[1:-1, 1] = h_f
        DropletMesh.set_xy(DropletXY)
        DropletBoundary.set_ydata(h_f)
        PressureMap.set_ydata(p_f)

        TRLabel.set_text(f'Simulation p(r=0) = {pMiddlePlot[frame]:.4g}' + (f'\nRigid p(r=0) = {Rigidp(t_f, rPlot[len(rPlot) // 2]):.4g}' if t_f < h_0 else ''))
        RigidPressure.set_ydata(Rigidp(t_f, rPlot) if t_f < h_0 else np.full_like(rPlot, np.nan))
        TimeBar.set_width(frame / Frames[-1])

        BRLabel.set_text(f't = {t_f:.5f}\nΔt = {dtResults[frame]:.3e}')
        BRTracker.set_xdata([t_f, t_f])
        BRMarker.set_data([t_f], [dtResults[frame]])
        TRTracker.set_xdata([t_f, t_f])
        TRMarker.set_data([t_f], [pMiddlePlot[frame]])
        return Artists

    Animation = FuncAnimation(fig, DrawFrame, frames=Frames, interval=1000/fps, blit=True)
    # Suppresses some errors that appear during playback (exiting last frame early).
    _Step = Animation._step
    def QuietStep(*args):
        return _Step(*args) if fig.canvas.manager is not None else False
    Animation.event_source.remove_callback(_Step)
    Animation.event_source.add_callback(QuietStep)
    plt.show()
    plt.close('all')










def PlotHicksPurvisFigure3(CompareHP = True, CompareJS = "None", SurfaceTension = True):
    # Supports CompareJS = ["None", "NoSurfaceTension", "YesSurfaceTension"]
    print("Plotting Hicks & Purvis Comparison...")
    rSim, hSim, pSim, tSim, tPlotValues = ScaleDataHP(True)
    JSResultsNoST = JSData.JSInnerWindow.get((1000, 0), {})
    JSResultsST = JSData.JSInnerWindow.get((3, 0), {})
    
    Styles = {-6:(1.5,(0,(4,1.6))), -5:(0.7,(0,(5,4))), -4:(0.8,(0,(1,2))), -3:(0.7,(0,(11,3,1.5,3))),
            -2:(0.7,(0,(7,4,1.5,4))), -1:(0.7,(0,(4,7))), 0:(1.5,'-'), 1:(0.7,(0,(10,3,2,3))),
            2:(0.7,(0,(5,3))), 3:(0.7,'-'), 4:(0.7,(0,(9,3))), 5:(0.7,(0,(4,4))), 6:(1.2,(0,(1,1)))}
    Colors = cm.viridis(np.linspace(0.05, 0.92, len(tPlotValues)))
    hp_norms, js_norms = [], []
    
    fig,(ax1, ax2)=plt.subplots(2,1,figsize=(9.2,7.4),sharex=True,gridspec_kw=dict(height_ratios=[418,446],hspace=0.06))
    for t, col in zip(tPlotValues, Colors):
        # Finds closest datapoint in simulation and attempts to draw it.
        SimTimeIndex = np.abs(tSim - t).argmin()
        h_curr, p_curr = hSim[SimTimeIndex], pSim[SimTimeIndex]

        if CompareHP:
            # Hicks & Purvis (2010) reference points
            rHPFig3a, hHPFig3a = HPFig3aResults[t]
            rHPFig3b, pHPFig3b = HPFig3bResults[t]
            lw,ls = Styles[t]
            ax1.plot(rHPFig3a, hHPFig3a, color="0.55", lw=0.95, ls=":", zorder=1)
            ax2.plot(rHPFig3b, pHPFig3b, color="0.55", lw=0.95, ls=":", zorder=1)
            L2h, Linfh = ComputeCurveErrors(rSim, h_curr, rHPFig3a, hHPFig3a, xMax=5.0)
            L2p, Linfp = ComputeCurveErrors(rSim, p_curr, rHPFig3b, pHPFig3b, xMax=5.0)
            hp_norms.append((t, L2h, Linfh, L2p, Linfp))
        if CompareJS in AllowedJSComparisonValues and CompareJS != "None":
            # James Sprittles reference points
            JSResults = JSResultsST[t] if CompareJS == "YesSurfaceTension" else JSResultsNoST[t]
            r_surf = JSResults.get("r_bar_shape", JSResults["r_bar"])
            f_surf = JSResults.get("f_bar_shape", JSResults["f_bar"])
            ax1.plot(r_surf, f_surf, color=col, ls="--", lw=1.15, zorder=3)
            ax2.plot(JSResults["r_bar"], JSResults["p_bar"], color=col, ls="--", lw=1.15, zorder=3)
            L2h, Linfh = ComputeCurveErrors(rSim, h_curr, r_surf, f_surf, xMax=5.0, fMax=10.0, OnlyCalculateLowerBranch=True)
            L2p, Linfp = ComputeCurveErrors(rSim, p_curr, JSResults["r_bar"], JSResults["p_bar"], xMax=5.0)
            js_norms.append((t, L2h, Linfh, L2p, Linfp))
            
        ax1.plot(rSim, h_curr, "-", color=col, lw=1.9, zorder=4)
        ax2.plot(rSim, p_curr, "-", color=col, lw=1.9, zorder=4)

    if hp_norms: PrintNormTable("Hicks & Purvis (Initial)", hp_norms)
    if js_norms: PrintNormTable("James Sprittles (Initial)", js_norms)

    # Match Hicks & Purvis Fig. 3 formatting
    for ax in (ax1, ax2):
        ax.tick_params(direction="in", top=True, right=True, length=5)
        ax.set_xlim(0, 5)
    ax1.set_ylim(0,10); ax2.set_ylim(0, 0.5 if SurfaceTension else 0.7)
    ax1.set_yticks(range(0,11,2)); ax2.set_yticks(np.arange(0.1, 0.5 if SurfaceTension else 0.7, 0.1))
    ax1.set_ylabel(r"Liquid surface height $\bar{h}$"); ax2.set_ylabel(r"Gas pressure $\bar{p}$"); ax2.set_xlabel(r'Radius $\bar{r}$')
    ax1.annotate(r'$\bar{t}=-6$', xy=(1.5,8.3), xytext=(0.15,9.0), va='center', arrowprops=dict(arrowstyle='-', lw=1.5, ls='--'))
    ax1.annotate(r'$\bar{t}=0$', xy=(2.38,5.72), xytext=(4.45,6.15), va='center', arrowprops=dict(arrowstyle='-', lw=1.5))
    ax1.annotate(r'$\bar{t}=6$', xy=(3.0,1.97), xytext=(4.45,1.0), va='center', arrowprops=dict(arrowstyle='-', lw=1.2, ls=':'))
    ax1.set_title(rf"Inner Region Comparison ($\bar{{t}} = -6 \dots 6$, {"Surface Tension: We = 3" if CompareJS == "YesSurfaceTension" else "No Surface Tension"})", loc="center")

    legend_elements = [Line2D([0], [0], color='black', lw=1.8, ls='-', label=r'Simulation')]
    if CompareHP: legend_elements.append(Line2D([0], [0], color='0.55', lw=1.2, ls=':', label='Hicks & Purvis'))
    if CompareJS in AllowedJSComparisonValues and CompareJS != "None": legend_elements.append(Line2D([0], [0], color="black", lw=1.35, ls="--", label="James Sprittles"))
    ax2.legend(handles=legend_elements, loc='upper right', frameon=True)
    plt.rcParams["path.snap"] = False
    fig.savefig(SavedPlots + "Initial_Plot.pdf", bbox_inches="tight")
    plt.show()





def PlotIntermediate():
    # Plots the intermediate region between HP Figure 3a and the overturning solution below.
    # JS only has data until 6s for We = 1000, so only do this when AddSurfaceTension = True
    print("Plotting Intermediate Evolution...")
    rSim, hSim, pSim, tSim, tPlotValues = ScaleDataHP(True, Mode="Intermediate")
    JSResultsST = JSData.JSExtensionCloseUp.get(0, {}).get("t_bar", {})

    Colors = cm.viridis(np.linspace(0.03, 0.97, len(tPlotValues)))
    js_norms = []
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 8.2), sharex=True, gridspec_kw=dict(hspace=0.10))
    for t, col in zip(tPlotValues, Colors):
        JSResult = JSResultsST[t]
        fp, sp = JSResult["film"], JSResult["shape"]
        ax1.plot(sp["r_bar"], sp["f_bar"], color=col, ls="--", lw=1.15, zorder=3)
        ax2.plot(fp["r_bar"], fp["p_bar"], color=col, ls="--", lw=1.15, zorder=3)

        # Finds closest datapoint in simulation and attempts to draw it.
        SimTimeIndex = np.abs(tSim - t).argmin()
        h_curr, p_curr = hSim[SimTimeIndex], pSim[SimTimeIndex]
        ax1.plot(rSim, h_curr, "-", color=col, lw=1.9, zorder=4)
        ax2.plot(rSim, p_curr, "-", color=col, lw=1.9, zorder=4)

        L2h, Linfh = ComputeCurveErrors(rSim, h_curr, sp["r_bar"], sp["f_bar"], xMax=9.0, fMax=160.0, OnlyCalculateLowerBranch=True)
        L2p, Linfp = ComputeCurveErrors(rSim, p_curr, fp["r_bar"], fp["p_bar"], xMax=9.0)
        js_norms.append((t, L2h, Linfh, L2p, Linfp))

    PrintNormTable("James Sprittles (Intermediate)", js_norms)

    ax1.set_yscale("log")
    for ax in (ax1, ax2):
        ax.set_xlim(0, 9)
        ax.tick_params(direction="in", top=True, right=True, length=5)
        ax.grid(alpha=0.25)
    ax1.set_ylim(0.15, 160); ax2.set_ylim(0, 0.34)
    ax1.set_ylabel(r"Liquid surface height $\bar{h}$"); ax2.set_ylabel(r"Gas pressure $\bar{p}$"); ax2.set_xlabel(r'Radius $\bar{r}$')
    ax1.set_title(rf"Intermediate Evolution ($\bar{{t}} = 6 \dots 40$, Surface Tension: We = 3)", loc="center")

    time_handles = [Line2D([0], [0], color=col, lw=1.8, label=rf"$\bar{{t}}={t}$") for t, col in zip(tPlotValues, Colors)]
    ax1.legend(handles=time_handles, ncol=len(tPlotValues), loc="lower center", frameon=False, fontsize=9, handlelength=1.5, columnspacing=1.0)
    legend_elements = [Line2D([0], [0], color="black", lw=1.7, ls="-", label="Simulation"), Line2D([0], [0], color="black", lw=1.35, ls="--", label="James Sprittles")]
    ax2.legend(handles=legend_elements, loc="upper right", frameon=True)
    plt.rcParams["path.snap"] = False
    fig.savefig(SavedPlots + "Intermediate_Plot.pdf", bbox_inches="tight")
    plt.show()





def PlotOverturning(MapOntoCircle = False):
    # Plots overturning capillary-wave model in outer drop coordinates (r/R, z/R, t after touchdown)
    # Note that this ONLY happens when we have surface tension effects!!
    print("Plotting Overturning Capillary Wave Motion...")
    rSim, hSim, _, tSim, tPlotValues = ScaleDataJS(True)
    JSResultsST = JSData.JSDropScale.get(0, {})
 
    Colors = cm.viridis(np.linspace(0.02, 0.92, len(tPlotValues)))
    js_norms = []
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 9.6), gridspec_kw=dict(hspace=0.18))
    for t, col in zip(tPlotValues, Colors):
        # James Sprittles reference points (Oh = 0, so we only go until t = 0.49 after touchdown)
        JSResults = JSResultsST[t]
        rJS = np.concatenate((-JSResults["r"][::-1], JSResults["r"]))
        zJS = np.concatenate((JSResults["z"][::-1], JSResults["z"]))
        ax1.plot(rJS, zJS, color=col, ls="--", lw=1.15, zorder=2)
        ax2.plot(JSResults["r"], JSResults["z"], color=col, ls="--", lw=1.15, zorder=2)

        # Finds closest datapoint in simulation and attempts to draw it.
        SimTimeIndex = np.abs(tSim - t).argmin()
        if MapOntoCircle:
            # Map parabolic perturbation onto descending unit circle (theta = r)
            m = (rSim >= 0.0) & (rSim <= np.pi)
            eta = hSim[SimTimeIndex][m] - (0.5 * rSim[m]**2 - tSim[SimTimeIndex])
            xPlot = (1.0 - eta) * np.sin(rSim[m])
            yPlot = np.maximum((1.0 - tSim[SimTimeIndex]) - (1.0 - eta) * np.cos(rSim[m]), 0.0)
        else:
            xPlot = rSim; yPlot = hSim[SimTimeIndex]
        ax1.plot(np.concatenate((-xPlot[::-1], xPlot)), np.concatenate((yPlot[::-1], yPlot)), "-", color=col, lw=1.9, zorder=3) # Plots full results: symmetric plot.
        ax2.plot(xPlot, yPlot, "-", color=col, lw=1.9, zorder=3)

        L2z, Linfz = ComputeCurveErrors(rSim, hSim[SimTimeIndex], JSResults["r"], JSResults["z"], xMax=1.2, OnlyCalculateLowerBranch=True)
        js_norms.append((t, L2z, Linfz))

    PrintNormTable("James Sprittles (Extended)", js_norms, IncludePressure=False)
        
    # Match James formatting.
    ax1.set_xlim(-1.8, 1.8)
    ax1.set_ylim(0.0, 2.6)
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(alpha=0.25); ax2.grid(alpha=0.25)
    ax1.set_ylabel("z / R"); ax2.set_ylabel("z / R")
    ax1.set_xlabel("x / R"); ax2.set_xlabel("r / R")
    ax2.set_xlim(0.0, 1.2); ax2.set_ylim(0.0, 0.65)
    ax2.set_aspect("equal", adjustable="box")
    ax1.set_title("Drop Scale (We = 3, Oh = 0): Full Drop & Near-Wall Capillary Waves", loc="center")
    
    # Top shared time colorbar-legend matching drop_scale.png
    time_elements = [Line2D([0], [0], color=col, lw=1.5, label=f"{t_val:g}") for col, t_val in zip(Colors, tPlotValues)]
    fig.legend(
        handles=time_elements, title="t (R/W after touchdown)", loc="upper center",
        ncol=len(tPlotValues), frameon=False, handlelength=1.4, columnspacing=1.0, bbox_to_anchor=(0.5, 0.99),
    )
    legend_elements = [
        Line2D([0], [0], color="black", lw=1.6, ls="-", label=("Simulation (Mapped onto Rigid Circle)" if MapOntoCircle else "Simulation")),
        Line2D([0], [0], color="black", lw=1.35, ls="--", label="James Sprittles"),
    ]
    ax2.legend(handles=legend_elements, loc="upper left", frameon=True, fontsize=9)
    plt.rcParams["path.snap"] = False
    fig.savefig(SavedPlots + "Extended_Plot" + ("_Circle.pdf" if MapOntoCircle else ".pdf"), bbox_inches="tight")
    plt.show()