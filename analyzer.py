import numpy as np
import librosa
from librosa import lpc
from scipy.signal import butter, find_peaks, freqz, lfilter, sosfilt

SR = 22050
MIN_DURATION = 0.8
VOICED_PROB_TH = 0.45
MIN_VOICED_FRAMES = 6


def load_audio(source, source_sr=None, target_sr=SR):
    if isinstance(source, str):
        y, _ = librosa.load(source, sr=target_sr, mono=True)
    else:
        y = np.asarray(source, dtype=np.float64)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if source_sr is not None and int(source_sr) != int(target_sr):
            y = librosa.resample(y, orig_sr=int(source_sr), target_sr=int(target_sr))
    raw_peak = float(np.max(np.abs(y))) if len(y) else 0.0
    return y.astype(np.float32), int(target_sr), raw_peak


def analyze(source, sr=None):
    y_raw, sr, raw_peak = load_audio(source, source_sr=sr)
    duration = len(y_raw) / sr
    if duration < MIN_DURATION:
        raise ValueError(f"音频太短（{duration:.2f} 秒），至少需要 {MIN_DURATION} 秒")

    peak_db = 20 * np.log10(raw_peak + 1e-10)
    if raw_peak < 1e-4:
        raise ValueError(
            f"录到的几乎是纯静音（峰值 {peak_db:.0f} dBFS）。请检查："
            "① Windows 设置→隐私→麦克风 是否允许桌面应用访问；"
            "② 界面上是否选择了正确的输入设备（可用「测试麦克风」按钮验证）。"
        )

    scale = float(np.percentile(np.abs(y_raw), 99.5))
    if scale <= 0:
        raise ValueError("音频无有效信号")
    y = np.clip(y_raw / scale, -1.0, 1.0)

    sos = butter(4, [70, 4000], btype="bandpass", fs=sr, output="sos")
    y = sosfilt(sos, y)
    m = float(np.max(np.abs(y)))
    if m > 0:
        y = y / m
    y = y.astype(np.float32)

    hop = 320
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=60, fmax=500, sr=sr, frame_length=2048, hop_length=hop
    )
    mask = (voiced_prob > VOICED_PROB_TH) & ~np.isnan(f0)
    pitch_note = None
    if int(np.sum(mask)) < MIN_VOICED_FRAMES:
        fb_f0, fb_mask = _fallback_f0(y, sr, len(f0), hop)
        if int(np.sum(fb_mask)) >= MIN_VOICED_FRAMES:
            f0, mask, pitch_note = fb_f0, fb_mask, "pyin 未检出，已用自相关法回退测音高"
            voiced_prob = np.where(fb_mask, 0.6, 0.0)
        else:
            raise ValueError(
                f"未能检测到足够的浊音段。诊断：输入峰值 {peak_db:.1f} dBFS，"
                f"最高浊音概率 {float(np.nanmax(voiced_prob)):.2f}（阈值 {VOICED_PROB_TH}），"
                f"自相关回退也仅找到 {int(np.sum(fb_mask))} 帧（需 {MIN_VOICED_FRAMES}）。"
                "常见原因：音频里没有人声（纯噪声/音乐/静音）、说话太轻、或设备选错。"
                "请靠近麦克风用正常音量连续说几句话再试。"
            )

    times = np.arange(len(f0)) * hop / sr
    segments = _voiced_segments(mask)
    centers = _pick_frames(y, sr, times, segments)

    F = _formants_from_envelope(y, sr, centers)
    hnrs = [_frame_hnr(y, sr, c, _local_f0(y, sr, c)) for c in centers]
    if not F:
        raise ValueError("共振峰提取失败，录音可能过于嘈杂")

    centroid = float(np.median(librosa.feature.spectral_centroid(y=y, sr=sr)))
    flatness = float(np.median(librosa.feature.spectral_flatness(y=y)))

    f0_valid = f0[mask]
    jitter = _jitter(segments, f0, mask)
    semitone_std = float(np.std(12 * np.log2(f0_valid / np.median(f0_valid))))
    hnr_db = float(np.median(hnrs)) if hnrs else 10.0

    features = {
        "duration": round(duration, 2),
        "voiced_ratio": round(float(np.mean(mask)), 3),
        "input_peak_dbfs": round(float(peak_db), 1),
        "_pitch_note": pitch_note,
        "f0_median": round(float(np.median(f0_valid)), 1),
        "f0_mean": round(float(np.mean(f0_valid)), 1),
        "f0_p10": round(float(np.percentile(f0_valid, 10)), 1),
        "f0_p90": round(float(np.percentile(f0_valid, 90)), 1),
        "f0_min": round(float(np.min(f0_valid)), 1),
        "f0_max": round(float(np.max(f0_valid)), 1),
        "jitter_pct": round(jitter * 100, 2),
        "pitch_semitone_std": round(semitone_std, 2),
        "hnr_db": round(hnr_db, 1),
        "F1": round(F[0], 0) if len(F) > 0 else None,
        "F2": round(F[1], 0) if len(F) > 1 else None,
        "F3": round(F[2], 0) if len(F) > 2 else None,
        "F4": round(F[3], 0) if len(F) > 3 else None,
        "formant_peaks": [round(v, 0) for v in F],
        "spectral_centroid": round(centroid, 0),
        "spectral_flatness": round(flatness, 4),
    }
    return {
        "features": features,
        "waveform": y,
        "sr": sr,
        "f0_track": f0,
        "f0_times": times,
    }


def _voiced_segments(mask):
    segs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= 2:
                segs.append((start, i))
            start = None
    if start is not None and len(mask) - start >= 2:
        segs.append((start, len(mask)))
    return segs


def _fallback_f0(y, sr, n_frames, hop):
    win = int(0.04 * sr)
    lo = max(2, int(sr / 500))
    hi = min(int(sr / 60), win - 1)
    f0 = np.full(n_frames, np.nan)
    mask = np.zeros(n_frames, dtype=bool)
    global_rms = float(np.sqrt(np.mean(y ** 2))) + 1e-12
    for i in range(n_frames):
        start = i * hop
        end = start + win
        if end > len(y):
            break
        seg = y[start:end].astype(np.float64)
        if np.sqrt(np.mean(seg ** 2)) < global_rms * 0.6:
            continue
        seg -= seg.mean()
        ac = np.correlate(seg, seg, "full")[win - 1:]
        if ac[0] <= 0:
            continue
        ac /= ac[0]
        r = float(np.max(ac[lo:hi]))
        if r >= 0.55:
            lag = lo + int(np.argmax(ac[lo:hi]))
            f0[i] = sr / lag
            mask[i] = True
    return f0, mask


def _pick_frames(y, sr, times, segments, max_frames=60):
    per_seg = max(2, max_frames // max(len(segments), 1))
    half = int(0.032 * sr)
    picks = []
    global_rms = float(np.sqrt(np.mean(y ** 2)))
    for s, e in segments:
        idx = np.linspace(s, e - 1, min(per_seg, e - s)).astype(int)
        for i in idx:
            c = int(times[i] * sr)
            if c - half < 0 or c + half > len(y):
                continue
            win = y[c - half:c + half]
            if np.sqrt(np.mean(win ** 2)) < global_rms * 0.15:
                continue
            picks.append(c)
    return picks[:max_frames]


def _formants_from_envelope(y, sr, centers, n_bins=2048):
    half = int(0.045 * sr)
    acc = np.zeros(n_bins)
    count = 0
    for c in centers:
        if c - half < 0 or c + half > len(y):
            continue
        frame = y[c - half:c + half].astype(np.float64)
        frame = lfilter([1.0, -0.97], [1.0], frame)
        try:
            a = lpc(frame + 1e-10, order=int(round(sr / 1000.0)) + 4)
            _, h = freqz(1.0, a, worN=n_bins, fs=sr)
        except Exception:
            continue
        acc += 10 * np.log10(np.abs(h) ** 2 + 1e-20)
        count += 1
    if count < 4:
        return None

    w = np.linspace(0, sr / 2, n_bins)
    i_lo = int(200 / (sr / 2) * (n_bins - 1))
    i_hi = int(min(5200, sr / 2 - 10) / (sr / 2) * (n_bins - 1))
    seg_w, seg_p = w[i_lo:i_hi], acc[i_lo:i_hi]
    if len(seg_p) < 20:
        return None

    bin_hz = (sr / 2) / (n_bins - 1)
    distance = max(3, int(180 / bin_hz))
    peaks, _ = find_peaks(seg_p, prominence=3.0, distance=distance)
    freqs = seg_w[peaks]
    if len(freqs) == 0:
        return None
    return sorted(float(v) for v in freqs[:6])


def _local_f0(y, sr, center):
    half = int(0.05 * sr)
    win = y[max(0, center - half):center + half].astype(np.float64)
    ac = np.correlate(win, win, "full")[len(win) - 1:]
    if ac[0] <= 0:
        return 150.0
    ac /= ac[0]
    lo, hi = int(sr / 450), int(sr / 70)
    hi = min(hi, len(ac) - 1)
    if hi <= lo:
        return 150.0
    lag = lo + int(np.argmax(ac[lo:hi]))
    return float(sr / lag)


def _frame_hnr(y, sr, center, f0):
    half = int(0.04 * sr)
    win = y[max(0, center - half):center + half].astype(np.float64)
    win = win - win.mean()
    if len(win) < int(0.02 * sr):
        return 10.0
    ac = np.correlate(win, win, "full")[len(win) - 1:]
    if ac[0] <= 0:
        return 10.0
    ac /= ac[0]
    lo = max(2, int(sr / (f0 * 1.25 + 1e-9)))
    hi = min(int(sr / max(f0 * 0.75, 60)), len(ac) - 1)
    if hi <= lo:
        return 10.0
    r = float(np.max(ac[lo:hi]))
    r = np.clip(r, 1e-4, 0.999)
    return float(10 * np.log10(r / (1 - r)))


def _jitter(segments, f0, mask):
    vals = []
    for s, e in segments:
        seg = f0[s:e]
        seg = seg[~np.isnan(seg)]
        if len(seg) < 3:
            continue
        d = np.abs(np.diff(seg))
        vals.append((float(np.mean(d) / (np.mean(seg) + 1e-9)), len(seg)))
    if not vals:
        return 0.02
    total = sum(w for _, w in vals)
    return sum(v * w for v, w in vals) / total
