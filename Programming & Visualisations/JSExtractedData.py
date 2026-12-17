# Data created by Gemini 4 Neon (Extra High).
"""
JSExtractedData.py
------------------
Loads the `dropbi` (JS) CSV datasets (`film.csv`, `shape.csv`, `hicks_purvis_fig3.csv`)
into structured NumPy arrays, matching the import pattern of `HPFig3ExtractedData.py`.

Usage:
    import JSExtractedData as JSData
    # If the CSVs are not in the same folder as this script, point to them once:
    # JSData.LoadAllJSData("./path/to/dropbi_folder")
"""

from pathlib import Path
import numpy as np

# ---------------------------------------------------------------------------
# Constants from the `dropbi` README (St = 1e4)
# ---------------------------------------------------------------------------
JS_ST = 1e4
JS_DELTA = JS_ST ** (-1.0 / 3.0)       # 0.0464158883...
_C2 = np.cbrt(2.0)
JS_R_SCALE = (_C2 ** 2) * JS_DELTA     # r = JS_R_SCALE * r_bar  (~0.07368)
JS_H_SCALE = _C2 * (JS_DELTA ** 2)     # h = JS_H_SCALE * f_bar  (~2.7144e-3)
JS_T_SCALE = _C2 * (JS_DELTA ** 2)     # t = JS_T_SCALE * t_bar  (~2.7144e-3)
JS_P_SCALE = _C2 / JS_DELTA            # p = JS_P_SCALE * p_bar  (~27.144)

# Optional: set this explicitly if your CSV files are in a fixed subfolder, e.g. Path("./dropbi")
DEFAULT_DATA_DIR = Path("./JSData")

# ---------------------------------------------------------------------------
# Module-level NumPy data containers (populated on import or via LoadAllJSData)
# ---------------------------------------------------------------------------
# JSFilmData[(We, Oh)]  -> list of dicts sorted by t_bar:
#     {'t_bar': float, 't': float, 'r_bar': ndarray, 'f_bar': ndarray, 'p_bar': ndarray}
JSFilmData = {}

# JSShapeData[(We, Oh)] -> list of dicts sorted by t_bar:
#     {'t_bar': float, 't': float, 'r': ndarray, 'z': ndarray, 'r_bar': ndarray, 'f_bar': ndarray}
JSShapeData = {}

# Raw Hicks & Purvis Fig. 3 point clouds from hicks_purvis_fig3.csv:
#     tuple of 1D numpy arrays (r_bar, value)
JSHPFig3aPoints = (np.array([]), np.array([]))   # panel == 'f'
JSHPFig3bPoints = (np.array([]), np.array([]))   # panel == 'p'

# Convenience pre-indexed dictionaries mirroring HPFig3aResults / HPFig3bResults:
#   JSInnerWindow[(We, Oh)][t_bar_int]  for t_bar_int in -6..6
#   JSExtensionCloseUp[Oh][target_key]  for We = 3 (t_bar in 6..40, t in 0.2..0.49)
#   JSDropScale[Oh][t_target]           for We = 3 (t in 0..0.49 or 0..1.8)
JSInnerWindow = {}
JSExtensionCloseUp = {}
JSDropScale = {}

DATA_LOADED = False
LOADED_DATA_DIR = None


# ---------------------------------------------------------------------------
# Internal CSV parsing helpers (auto-detects comma vs. tab/whitespace)
# ---------------------------------------------------------------------------
def _split_line(line, delimiter):
    if delimiter == ",":
        return [tok.strip() for tok in line.strip().split(",")]
    return line.strip().split()


def _detect_delimiter(header_line):
    return "," if "," in header_line else None


def _norm_we(val):
    return int(round(float(val)))


def _norm_oh(val):
    v = round(float(val), 6)
    return 0 if v == 0.0 else v


def _find_data_dir(data_dir=None):
    candidates = []
    if data_dir is not None:
        candidates.append(Path(data_dir))
    if DEFAULT_DATA_DIR is not None:
        candidates.append(Path(DEFAULT_DATA_DIR))
    here = Path(__file__).resolve().parent
    cwd = Path.cwd()
    candidates.extend([
        here,
        here / "dropbi",
        here / "Data",
        here / "JSData",
        cwd,
        cwd / "dropbi",
        cwd / "Data",
    ])
    for path in candidates:
        if path.exists() and (
            (path / "film.csv").exists()
            or (path / "shape.csv").exists()
            or (path / "hicks_purvis_fig3.csv").exists()
        ):
            return path
    return None


def _load_film_csv(filepath):
    """Parse film.csv -> dict[(We, Oh)] = list of profile dicts of numpy arrays."""
    grouped = {}
    with open(filepath, "r", encoding="utf-8-sig") as fh:
        header = ""
        for line in fh:
            if line.strip():
                header = line
                break
        delim = _detect_delimiter(header)
        cols = _split_line(header, delim)
        idx = {name: i for i, name in enumerate(cols)}

        for line in fh:
            if not line.strip():
                continue
            parts = _split_line(line, delim)
            we = _norm_we(parts[idx["We"]])
            oh = _norm_oh(parts[idx["Oh"]])
            t_bar_str = parts[idx["t_bar"]]
            t_str = parts[idx["t"]]
            key = (we, oh, t_bar_str, t_str)

            if key not in grouped:
                grouped[key] = {
                    "We": we,
                    "Oh": oh,
                    "t_bar": float(t_bar_str),
                    "t": float(t_str),
                    "r_bar": [],
                    "f_bar": [],
                    "p_bar": [],
                }
            rec = grouped[key]
            rec["r_bar"].append(float(parts[idx["r_bar"]]))
            rec["f_bar"].append(float(parts[idx["f_bar"]]))
            rec["p_bar"].append(float(parts[idx["p_bar"]]))

    data = {}
    for rec in grouped.values():
        case_key = (rec["We"], rec["Oh"])
        profile = {
            "t_bar": rec["t_bar"],
            "t": rec["t"],
            "r_bar": np.asarray(rec["r_bar"], dtype=np.float64),
            "f_bar": np.asarray(rec["f_bar"], dtype=np.float64),
            "p_bar": np.asarray(rec["p_bar"], dtype=np.float64),
        }
        data.setdefault(case_key, []).append(profile)

    for case_key in data:
        data[case_key].sort(key=lambda d: d["t_bar"])
    return data


def _load_shape_csv(filepath):
    """Parse shape.csv -> dict[(We, Oh)] = list of profile dicts of numpy arrays.
    Preserves arc-length ordering (important for overhanging/overturning drops).
    """
    grouped = {}
    with open(filepath, "r", encoding="utf-8-sig") as fh:
        header = ""
        for line in fh:
            if line.strip():
                header = line
                break
        delim = _detect_delimiter(header)
        cols = _split_line(header, delim)
        idx = {name: i for i, name in enumerate(cols)}

        for line in fh:
            if not line.strip():
                continue
            parts = _split_line(line, delim)
            we = _norm_we(parts[idx["We"]])
            oh = _norm_oh(parts[idx["Oh"]])
            t_bar_str = parts[idx["t_bar"]]
            t_str = parts[idx["t"]]
            key = (we, oh, t_bar_str, t_str)

            if key not in grouped:
                grouped[key] = {
                    "We": we,
                    "Oh": oh,
                    "t_bar": float(t_bar_str),
                    "t": float(t_str),
                    "r": [],
                    "z": [],
                }
            rec = grouped[key]
            rec["r"].append(float(parts[idx["r"]]))
            rec["z"].append(float(parts[idx["z"]]))

    data = {}
    for rec in grouped.values():
        case_key = (rec["We"], rec["Oh"])
        r_arr = np.asarray(rec["r"], dtype=np.float64)
        z_arr = np.asarray(rec["z"], dtype=np.float64)
        profile = {
            "t_bar": rec["t_bar"],
            "t": rec["t"],
            "r": r_arr,
            "z": z_arr,
            # Inner-variable conversion matching Fig. 1 and Fig. 2
            "r_bar": r_arr / JS_R_SCALE,
            "f_bar": z_arr / JS_H_SCALE,
        }
        data.setdefault(case_key, []).append(profile)

    for case_key in data:
        data[case_key].sort(key=lambda d: d["t_bar"])
    return data


def _load_hp_fig3_csv(filepath):
    """Parse hicks_purvis_fig3.csv -> ((r_f, f_val), (r_p, p_val))."""
    rf, vf = [], []
    rp, vp = [], []
    with open(filepath, "r", encoding="utf-8-sig") as fh:
        header = ""
        for line in fh:
            if line.strip():
                header = line
                break
        delim = _detect_delimiter(header)
        cols = _split_line(header, delim)
        idx = {name: i for i, name in enumerate(cols)}

        for line in fh:
            if not line.strip():
                continue
            parts = _split_line(line, delim)
            panel = parts[idx["panel"]].strip().lower()
            r_val = float(parts[idx["r_bar"]])
            y_val = float(parts[idx["value"]])
            if panel == "f":
                rf.append(r_val)
                vf.append(y_val)
            elif panel == "p":
                rp.append(r_val)
                vp.append(y_val)

    return (
        (np.asarray(rf, dtype=np.float64), np.asarray(vf, dtype=np.float64)),
        (np.asarray(rp, dtype=np.float64), np.asarray(vp, dtype=np.float64)),
    )


# ---------------------------------------------------------------------------
# Public lookup helpers
# ---------------------------------------------------------------------------
def _nearest_profile(profiles, t_bar=None, t=None, tol=None):
    if not profiles:
        return None
    if t_bar is not None:
        times = np.array([p["t_bar"] for p in profiles])
        i = int(np.argmin(np.abs(times - t_bar)))
        if tol is not None and abs(times[i] - t_bar) > tol:
            return None
        return profiles[i]
    if t is not None:
        times = np.array([p["t"] for p in profiles])
        i = int(np.argmin(np.abs(times - t)))
        if tol is not None and abs(times[i] - t) > tol:
            return None
        return profiles[i]
    raise ValueError("Specify either t_bar or t.")


def GetFilmProfile(We, Oh, t_bar=None, t=None, tol=None):
    """Return nearest film.csv profile dict for (We, Oh) at target t_bar or t."""
    key = (_norm_we(We), _norm_oh(Oh))
    return _nearest_profile(JSFilmData.get(key, []), t_bar=t_bar, t=t, tol=tol)


def GetShapeProfile(We, Oh, t_bar=None, t=None, tol=None):
    """Return nearest shape.csv profile dict for (We, Oh) at target t_bar or t."""
    key = (_norm_we(We), _norm_oh(Oh))
    return _nearest_profile(JSShapeData.get(key, []), t_bar=t_bar, t=t, tol=tol)


def _build_convenience_views():
    """Populate JSInnerWindow, JSExtensionCloseUp, and JSDropScale dicts."""
    JSInnerWindow.clear()
    JSExtensionCloseUp.clear()
    JSDropScale.clear()

    # 1. Inner window: We in (1000, 3), Oh in (0, 0.01), t_bar = -6..6
    for we in (1000, 3):
        for oh in (0, 0.01):
            case_dict = {}
            for tb in range(-6, 7):
                fp = GetFilmProfile(we, oh, t_bar=tb, tol=0.35)
                sp = GetShapeProfile(we, oh, t_bar=tb, tol=0.35)
                if fp is None and sp is None:
                    continue
                entry = {}
                if fp is not None:
                    entry.update({
                        "t_bar": fp["t_bar"],
                        "t": fp["t"],
                        "r_bar": fp["r_bar"],
                        "f_bar": fp["f_bar"],
                        "p_bar": fp["p_bar"],
                    })
                if sp is not None:
                    entry.setdefault("t_bar", sp["t_bar"])
                    entry.setdefault("t", sp["t"])
                    entry["r_bar_shape"] = sp["r_bar"]
                    entry["f_bar_shape"] = sp["f_bar"]
                case_dict[tb] = entry
            if case_dict:
                JSInnerWindow[(we, oh)] = case_dict

    # 2. Extension close-up (Fig. 2): We = 3, t_bar = 6..40 and t = 0.2..0.49
    for oh in (0, 0.01):
        ext = {"t_bar": {}, "t": {}}
        for tb in (6, 8, 10, 15, 20, 30, 40):
            fp = GetFilmProfile(3, oh, t_bar=tb, tol=1.0)
            sp = GetShapeProfile(3, oh, t_bar=tb, tol=1.0)
            if fp is not None or sp is not None:
                ext["t_bar"][tb] = {"film": fp, "shape": sp}
        for t_val in (0.2, 0.3, 0.4, 0.49):
            fp = GetFilmProfile(3, oh, t=t_val, tol=0.02)
            sp = GetShapeProfile(3, oh, t=t_val, tol=0.02)
            if fp is not None or sp is not None:
                ext["t"][t_val] = {"film": fp, "shape": sp}
        if ext["t_bar"] or ext["t"]:
            JSExtensionCloseUp[oh] = ext

    # 3. Drop scale (Fig. 3): We = 3
    for oh, targets in (
        (0, (0.0, 0.1, 0.2, 0.3, 0.4, 0.49)),
        (0.01, (0.0, 0.1, 0.2, 0.3, 0.4, 0.49, 0.7, 0.9, 1.2, 1.5, 1.8)),
    ):
        ds = {}
        for t_val in targets:
            sp = GetShapeProfile(3, oh, t=t_val, tol=0.02)
            if sp is not None:
                ds[t_val] = sp
        if ds:
            JSDropScale[oh] = ds


def LoadAllJSData(data_dir=None, verbose=True):
    """Load film.csv, shape.csv, and hicks_purvis_fig3.csv into NumPy arrays."""
    global JSHPFig3aPoints, JSHPFig3bPoints, DATA_LOADED, LOADED_DATA_DIR

    folder = _find_data_dir(data_dir)
    if folder is None:
        if verbose:
            print(
                "[JSExtractedData] CSV files not found automatically. "
                "Call JSExtractedData.LoadAllJSData('path/to/folder') or set DEFAULT_DATA_DIR."
            )
        DATA_LOADED = False
        return False

    JSFilmData.clear()
    JSShapeData.clear()

    film_path = folder / "film.csv"
    shape_path = folder / "shape.csv"
    hp_path = folder / "hicks_purvis_fig3.csv"

    if film_path.exists():
        JSFilmData.update(_load_film_csv(film_path))
    elif verbose:
        print(f"[JSExtractedData] Warning: {film_path} not found.")

    if shape_path.exists():
        JSShapeData.update(_load_shape_csv(shape_path))
    elif verbose:
        print(f"[JSExtractedData] Warning: {shape_path} not found.")

    if hp_path.exists():
        JSHPFig3aPoints, JSHPFig3bPoints = _load_hp_fig3_csv(hp_path)
    elif verbose:
        print(f"[JSExtractedData] Warning: {hp_path} not found.")

    _build_convenience_views()
    DATA_LOADED = True
    LOADED_DATA_DIR = folder

    if verbose:
        print(
            f"[JSExtractedData] Loaded JS data from '{folder}': "
            f"film cases={list(JSFilmData.keys())}, "
            f"shape cases={list(JSShapeData.keys())}, "
            f"HP pts=(f:{len(JSHPFig3aPoints[0])}, p:{len(JSHPFig3bPoints[0])})."
        )
    return True


# Auto-load on import if files are in a standard location
LoadAllJSData(verbose=False)