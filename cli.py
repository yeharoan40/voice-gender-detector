import argparse
import json
import sys

import numpy as np

import analyzer
import classifier


def report(res, as_json=False):
    if "error" in res:
        print(f"错误：{res['error']}")
        return 1
    if as_json:
        out = {k: v for k, v in res.items() if k not in ("waveform", "f0_track", "f0_times")}
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    print(res["summary"])
    if res["reasons"]:
        print("\n判别依据：")
        for r in res["reasons"]:
            print(f"· {r}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="男女声识别 + 伪音检测")
    ap.add_argument("files", nargs="*", help="音频文件（wav/mp3/flac/ogg/m4a）")
    ap.add_argument("--record", type=float, default=0, help="先录制指定秒数再分析")
    ap.add_argument("--device", type=int, default=None, help="输入设备序号（可用 python -c \"import sounddevice as sd; print(sd.query_devices())\" 查看）")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出完整结果")
    args = ap.parse_args()

    if not args.files and not args.record:
        print("用法：python cli.py 文件.wav [--json]  或  python cli.py --record 8 [--json]")
        return 1

    code = 0
    for path in args.files:
        print(f"\n===== {path} =====")
        try:
            res = classifier.classify(analyzer.analyze(path))
        except Exception as e:
            print(f"错误：{e}")
            code = 1
            continue
        code = report(res, args.json) or code

    if args.record > 0:
        from recorder import Recorder
        import time
        rec = Recorder(device=args.device)
        print(f"\n开始录音 {args.record} 秒，请说话…")
        rec.start()
        t0 = time.time()
        while time.time() - t0 < args.record:
            time.sleep(0.2)
            print(f"\r峰值 {20 * np.log10(rec.level + 1e-9):6.1f} dBFS", end="", flush=True)
        audio = rec.stop()
        print()
        res = classifier.classify(analyzer.analyze(audio, sr=rec.samplerate))
        code = report(res, args.json) or code

    return code


if __name__ == "__main__":
    sys.exit(main())
