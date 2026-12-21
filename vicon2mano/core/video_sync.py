"""Map RealSense frame timestamps onto a Vicon trial's clock.

RealSense frames carry the recording PC's clock (epoch ms). Vicon writes the
capture's ``START_TIME`` into the trial's ``.xcp`` in its own PC's local time,
which is UTC+1 throughout June 2025. Between those two clocks there is an
offset of 0.38-0.94 s that drifts (by up to 0.15 s within a session, and by
0.45 s within one day: P14 -> P15), so it is measured per trial::

    vicon_t [s] = (rs_ms - vicon_start_ms) / 1000 + offset

Two ways to measure ``offset``:

1. **Trigger pulse** - the RealSense recorder sends a 1 s TTL pulse when it
   starts (``triggerlog_*.csv``, first ``trigger_sent=true`` row), which Vicon
   records on its ``Sync`` analog channel. It was captured in 18 of 67
   synced trials. The channel otherwise carries 50 Hz mains bursts, and some
   exports have no Devices section at all.
2. **Motion cross-correlation** - hand-marker speed vs video frame-difference
   energy, per camera; trust the camera with the higher r. Against the pulse
   (18 trials, 36 camera lags): 35 within -49..+13 ms (median -16 ms, hence
   ``XCORR_BIAS_S``), and one locked 3 s off - always the lower-r camera.
   A >50 ms disagreement between the cameras flags a trial to check by eye.

EMG (Novecento+, its own clock from t=0) records the same sync line on AUX 1 as
Vicon on ``Sync``: ``emg_t = vicon_t + lag`` from ``mask_offset`` of the two
``sync_mask``s, whatever the pattern (pulse, bursts, train). See docs/emg.md.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

from vicon2mano.core.dataset import REPO_ROOT, _normalise_name, find_session_file, load_trial_sessions
from vicon2mano.core.loader import load_csv

VICON_UTC_SHIFT_MS = 3600_000  # .xcp local time minus UTC
SYNC_OVERRIDES = REPO_ROOT / "configs" / "sync_overrides.csv"
XCORR_BIAS_S = 0.016  # motion_lag reads early: median of 35 camera lags vs the trigger pulse (docs/video_sync.md)


def _ms(stamp: str) -> int:
    return int(np.datetime64(stamp.replace(" DST", "").replace(" ", "T"), "ms").astype(np.int64))


def vicon_start_ms(vicon_csv: Path) -> int:
    """Epoch ms (UTC) at which the Vicon capture started, from the trial's .xcp."""
    txt = Path(vicon_csv).with_suffix(".xcp").read_text(errors="ignore")
    starts = re.findall(r'END_TIME="[^"]+"[^/]*?START_TIME="([^"]+)"\s*/>', txt)  # last = the capture
    return _ms(starts[-1]) - VICON_UTC_SHIFT_MS


def trigger_log_ms(rs_dir: Path) -> int | None:
    """Epoch ms of the first trigger_sent=true row of rs_dir's triggerlog, or None."""
    for log in Path(rs_dir).glob("triggerlog_*.csv"):
        with open(log) as f:
            return next((_ms(r[0]) for r in csv.reader(f) if len(r) > 2 and r[2] == "true"), None)
    return None


def sync_overrides(path: Path = SYNC_OVERRIDES) -> dict[tuple[str, str], dict]:
    """{(trial, stream): row} of manual sync decisions; trial = "<P>/<Trial>_<cond>", stream = "video" | "emg".

    A row with an offset_s overrides the automatic offset; a row without one records that the automatic
    offset was checked by eye (checked_by, date).
    """
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {(r["trial"], r["stream"]): r for r in csv.DictReader(f)}


def find_vicon_csv(rs_dir: Path) -> Path | None:
    """Vicon CSV for <root>/<P>/<Trial>/<cond>/RealSense, via <root>/manual_frames.csv."""
    rs_dir = Path(rs_dir).resolve()
    root, p, trial, cond = rs_dir.parents[3], *rs_dir.parts[-4:-1]
    sessions = load_trial_sessions(root / "manual_frames.csv").get(p, {})
    name = next((v for k, v in sessions.items() if _normalise_name(k) == _normalise_name(trial + cond)), None)
    return find_session_file(root / p / p, name) if name else None


def read_sync_channel(vicon_csv: Path) -> tuple[np.ndarray, float] | None:
    """The Devices-section ``Sync`` analog channel and its rate (Hz); None for a trajectories-only export."""
    with open(vicon_csv, encoding="latin-1") as f:
        if not f.readline().strip().endswith("Devices"):  # latin-1 reads a BOM as "ï»¿"
            return None
        rate = float(f.readline().split(",")[0])
        f.readline()
        header = [h.strip() for h in f.readline().split(",")]
        if "Sync" not in header:
            return None
        k = header.index("Sync")
        f.readline()
        sig = []
        for line in f:
            cells = line.split(",")
            if len(cells) <= k or not cells[0].strip():
                break
            sig.append(float(cells[k]) if cells[k].strip() else np.nan)
    return np.array(sig), rate


def find_trigger_pulse(sig: np.ndarray, rate: float, width_s: float = 1.0, tol: float = 0.05) -> float | None:
    """Onset (s) of the first single high plateau lasting width_s +- tol, or None."""
    hi = np.r_[False, sig > 0.5, False]
    edges = np.flatnonzero(np.diff(hi.astype(int)))
    for a, b in zip(edges[::2], edges[1::2]):
        if abs((b - a) / rate - width_s) <= tol * width_s:
            return float(a / rate)
    return None


def load_trajectories(vicon_csv: Path) -> tuple[np.ndarray, list[str], float]:
    """(markers (T, N, 3) mm, labels, Trajectories rate in Hz) of a Vicon trial CSV."""
    X, labels = load_csv(str(vicon_csv))
    return X, labels, trajectories_rate(vicon_csv)


def trajectories_rate(vicon_csv: Path) -> float:
    """The Trajectories section's rate (Hz) of a Vicon trial CSV."""
    with open(vicon_csv, encoding="latin-1") as f:
        return next(float(next(f).split(",")[0]) for line in f if line.strip().endswith("Trajectories"))


def hand_speed(X: np.ndarray, labels: list[str], rate: float) -> tuple[np.ndarray, np.ndarray]:
    """(t [s], median hand-marker speed [mm/s]) between consecutive Vicon frames."""
    hand = [i for i, n in enumerate(labels) if not n.split(":")[-1].lower().startswith("forearm")]
    sp = np.nanmedian(np.linalg.norm(np.diff(X[:, hand], axis=0), axis=2), axis=1) * rate
    return (np.arange(len(sp)) + 0.5) / rate, np.nan_to_num(sp)


def finger_speed(X: np.ndarray, labels: list[str], rate: float) -> np.ndarray:
    """Median finger-marker speed relative to the palm centroid [mm/s], running-median filtered over ~0.1 s.

    The filter removes single-frame spikes from palm-marker dropouts or label swaps, which jerk the centroid.
    """
    from scipy.ndimage import median_filter
    name = [n.split(":")[-1].lower() for n in labels]
    fingers = [i for i, n in enumerate(name) if n.startswith(("thumb", "index", "middle", "ring", "pinky"))]
    palm = np.nanmean(X[:, [i for i, n in enumerate(name) if n.startswith("palm")]], axis=1, keepdims=True)
    sp = np.nan_to_num(np.nanmedian(np.linalg.norm(np.diff(X[:, fingers] - palm, axis=0), axis=2), axis=1) * rate)
    return median_filter(sp, size=int(rate * 0.1) | 1)


def motion_lag(video_t: np.ndarray, video_motion: np.ndarray, vicon_t: np.ndarray, vicon_speed: np.ndarray,
               search_s: float = 3.0, step_s: float = 0.005) -> tuple[float, float]:
    """(lag, r): the shift added to video_t that best correlates log-motion with log-speed."""
    lags = np.arange(-search_s, search_s + step_s / 2, step_s)
    r = np.full(len(lags), -1.0)
    for i, lag in enumerate(lags):
        v = np.interp(video_t + lag, vicon_t, vicon_speed, left=np.nan, right=np.nan)
        ok = ~np.isnan(v)
        if ok.sum() > 100:
            r[i] = np.corrcoef(np.log1p(v[ok]), np.log1p(video_motion[ok]))[0, 1]
    return float(lags[r.argmax()]), float(r.max())


def sync_mask(sig: np.ndarray, fs: float, threshold: float, keep_s: float = 0.2) -> np.ndarray:
    """1 kHz boolean mask of where a sync channel is off its baseline (median) by more than threshold.

    A segment already high at the recording start has an unknown onset: only its last
    keep_s is kept, so its falling edge is what gets matched.
    """
    m = np.abs(sig - np.nanmedian(sig)) > threshold
    k = int(round(fs / 1000))
    m = m[: len(m) // k * k].reshape(-1, k).any(1)
    if m.size and m[0]:
        end = int(np.argmin(m)) if not m.all() else m.size
        m[: max(0, end - int(keep_s * 1000))] = False
    return m


def mask_offset(a: np.ndarray, v: np.ndarray) -> tuple[float, float, float]:
    """(lag s, IoU, ambiguity) aligning two 1 kHz sync masks so a(t + lag) ~ v(t).

    Ambiguity = second-highest local maximum of the overlap / the highest (0 = unique).
    """
    from scipy.signal import find_peaks
    n = 1 << int(np.ceil(np.log2(len(a) + len(v))))
    c = np.fft.irfft(np.fft.rfft(a.astype(float), n) * np.conj(np.fft.rfft(v.astype(float), n)), n)
    c = np.r_[c[n - len(v) + 1:], c[: len(a)]]          # lags -len(v)+1 .. len(a)-1
    i = int(np.argmax(c))
    peaks = np.sort(c[find_peaks(c, distance=200, prominence=0.05 * c.max())[0]])  # prominence: FFT ripple on a ramp is not a peak
    best = c[i]
    second = peaks[-2] if len(peaks) > 1 else 0.0
    return (i - len(v) + 1) / 1000, float(best / max(a.sum() + v.sum() - best, 1)), float(second / best) if best else 1.0
