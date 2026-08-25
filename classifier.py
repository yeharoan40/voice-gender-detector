import numpy as np


MALE_FORMANT_REF = np.array([480.0, 1420.0, 2520.0, 3450.0])

PITCH_BOUNDARY = 163.0
PITCH_SLOPE = 14.0
FORMANT_BOUNDARY = 1.075
FORMANT_SLOPE = 0.05

MATCH_TOL = 0.45
MIN_PEAKS_FOR_SCALE = 2

PITCH_W = 0.66
FORMANT_W = 0.34


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _formant_scale(peaks):
    ratios = []
    for p in peaks:
        k = int(np.argmin(np.abs(MALE_FORMANT_REF - p)))
        if abs(p - MALE_FORMANT_REF[k]) / MALE_FORMANT_REF[k] <= MATCH_TOL:
            ratios.append(p / MALE_FORMANT_REF[k])
    if len(ratios) < MIN_PEAKS_FOR_SCALE:
        return None, []
    return float(np.median(ratios)), ratios


def classify(result):
    f = result["features"]
    f0 = float(f["f0_median"])

    pitch_score = float(np.clip(_sigmoid((f0 - PITCH_BOUNDARY) / PITCH_SLOPE), 0.001, 0.999))

    scale, ratios = _formant_scale(f["formant_peaks"])
    if scale is not None:
        formant_score = float(
            np.clip(_sigmoid((scale - FORMANT_BOUNDARY) / FORMANT_SLOPE), 0.001, 0.999)
        )
        female_p = PITCH_W * pitch_score + FORMANT_W * formant_score
    else:
        formant_score = None
        female_p = pitch_score
        f["_formant_note"] = "共振峰信息不足，仅基于音高判断"

    d = (pitch_score - formant_score) if formant_score is not None else 0.0
    mtf_raw = float(np.clip((d - 0.24) / 0.20, 0.0, 1.0)) if formant_score is not None else 0.0
    ftm_raw = float(np.clip((-d - 0.24) / 0.20, 0.0, 1.0)) if formant_score is not None else 0.0

    jitter = f["jitter_pct"]
    st_std = f["pitch_semitone_std"]
    hnr = f["hnr_db"]
    duration = f["duration"]

    reasons = []

    if mtf_raw > 0:
        reasons.append(
            f"平均音高 {f0:.0f} Hz 属女声区间，但共振峰结构（声道比例 {scale:.2f}）接近男性"
        )
        if duration >= 3.0 and st_std < 0.9:
            mtf_raw += 0.06
            reasons.append("音高异常平稳，像刻意保持的假声")
        elif st_std > 5.5 or jitter > 3.5:
            mtf_raw += 0.07
            reasons.append(f"音高抖动偏大（{jitter:.1f}%），声带控制不自然")
        if hnr < 12:
            mtf_raw += 0.05
            reasons.append(f"气息声明显（HNR {hnr:.1f} dB），常见于男伪女的气声技巧")

    if ftm_raw > 0:
        reasons.append(
            f"平均音高 {f0:.0f} Hz 属男声区间，但共振峰结构（声道比例 {scale:.2f}）偏向女性声道"
        )
        if st_std > 5.5 or jitter > 3.5:
            ftm_raw += 0.07
            reasons.append(f"音高抖动偏大（{jitter:.1f}%），压嗓不够稳定")

    mtf_prob = min(0.97, mtf_raw)
    ftm_prob = min(0.97, ftm_raw)

    if max(mtf_prob, ftm_prob) >= 0.45:
        if mtf_prob >= ftm_prob:
            disguise = {"type": "male_to_female", "probability": round(mtf_prob, 2)}
        else:
            disguise = {"type": "female_to_male", "probability": round(ftm_prob, 2)}
    else:
        disguise = None

    if disguise is None:
        presented = "女声" if female_p >= 0.5 else "男声"
        physio = presented
        confidence = round(max(female_p, 1 - female_p), 2)
    else:
        if disguise["type"] == "male_to_female":
            presented, physio = "女声", "男"
        else:
            presented, physio = "男声", "女"
        confidence = round(disguise["probability"], 2)

    summary = _summary(presented, physio, disguise, f, scale, female_p)

    result.update({
        "presented_gender": presented,
        "physiological_guess": physio,
        "confidence": confidence,
        "female_probability": round(float(female_p), 3),
        "pitch_score": round(pitch_score, 3),
        "formant_score": round(formant_score, 3) if formant_score is not None else None,
        "formant_scale": round(scale, 3) if scale is not None else None,
        "disguise": disguise,
        "reasons": reasons,
        "summary": summary,
    })
    return result


def _summary(presented, physio, disguise, f, scale, female_p):
    lines = []
    if disguise is None:
        g = "女声" if female_p >= 0.5 else "男声"
        p = max(female_p, 1 - female_p)
        lines.append(f"识别结果：{g}（置信度 {p*100:.0f}%）")
        lines.append("未检出明显伪音特征")
    else:
        if disguise["type"] == "male_to_female":
            lines.append(f"识别结果：疑似【男伪女】伪音（嫌疑度 {disguise['probability']*100:.0f}%）")
            lines.append("听感为女声，但发声者生理声道特征更接近男性")
        else:
            lines.append(f"识别结果：疑似【女伪男】伪音（嫌疑度 {disguise['probability']*100:.0f}%）")
            lines.append("听感为男声，但发声者生理声道特征更接近女性")
    lines.append("")
    lines.append(f"基频中位数：{f['f0_median']} Hz（男声典型 85~160，女声典型 165~280）")
    peaks = f.get("formant_peaks") or []
    if peaks:
        shown = " / ".join(f"{v:.0f}" for v in peaks[:4])
        lines.append(f"共振峰位置（Hz）：{shown}")
    if scale is not None:
        lines.append(f"声道比例指数：{scale:.2f}（男性 ≈1.00，女性 ≈1.16）")
    if f.get("_formant_note"):
        lines.append(f"注意：{f['_formant_note']}")
    lines.append(f"音高波动：±{f['pitch_semitone_std']} 半音，微抖动 {f['jitter_pct']}%")
    lines.append(f"谐噪比 HNR：{f['hnr_db']} dB")
    return "\n".join(lines)
