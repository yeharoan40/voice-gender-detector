import threading
import time
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
import sounddevice as sd

import analyzer
import classifier
from recorder import Recorder, input_devices


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("男女声识别 · 伪音检测")
        self.root.geometry("900x700")
        self.root.minsize(780, 600)

        self.recorder = None
        self.audio = None
        self.audio_sr = None
        self.result = None
        self._rec_timer = None
        self._rec_start = None
        self._devices = []

        self._build_ui()
        self._refresh_devices()

    def _build_ui(self):
        top = ttk.Frame(self.root, padding=(10, 10, 10, 4))
        top.pack(fill=tk.X)

        self.btn_record = ttk.Button(top, text="● 开始录音", command=self.toggle_record)
        self.btn_record.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_file = ttk.Button(top, text="打开音频文件…", command=self.open_file)
        self.btn_file.pack(side=tk.LEFT)

        dev_row = ttk.Frame(self.root, padding=(10, 2))
        dev_row.pack(fill=tk.X)

        ttk.Label(dev_row, text="输入设备：").pack(side=tk.LEFT)
        self.device_combo = ttk.Combobox(dev_row, state="readonly", width=42)
        self.device_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.device_combo.bind("<<ComboboxSelected>>", lambda e: None)

        ttk.Button(dev_row, text="刷新", width=6, command=self._refresh_devices).pack(side=tk.LEFT)
        ttk.Button(dev_row, text="🎤 测试麦克风(3秒)", command=self.test_mic).pack(side=tk.LEFT, padx=(8, 0))

        level_row = ttk.Frame(self.root, padding=(12, 2))
        level_row.pack(fill=tk.X)
        self.level_canvas = tk.Canvas(level_row, height=14, bg="#e8e8e8", highlightthickness=1,
                                      highlightbackground="#bbb")
        self.level_canvas.pack(fill=tk.X)
        self.level_text = ttk.Label(level_row, text="电平（仅录音时显示）")
        self.level_text.pack(anchor=tk.W)

        self.rec_label = ttk.Label(self.root, text="点击「开始录音」，正常音量连续说 3 秒以上，再点「停止并分析」",
                                   padding=(12, 2))
        self.rec_label.pack(anchor=tk.W)

        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(self.root, textvariable=self.status_var, padding=(12, 2), foreground="#555").pack(anchor=tk.W)

        self.canvas = tk.Canvas(self.root, height=210, bg="#f4f4f4", highlightthickness=0)
        self.canvas.pack(fill=tk.X, padx=10, pady=4)

        result_frame = ttk.LabelFrame(self.root, text=" 识别结果 ", padding=10)
        result_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        self.result_big = tk.Label(result_frame, text="等待分析",
                                   font=("Microsoft YaHei", 20, "bold"), fg="#333")
        self.result_big.pack(anchor=tk.W)

        self.summary_text = tk.Text(result_frame, height=13, wrap=tk.WORD, relief=tk.FLAT,
                                    font=("Microsoft YaHei", 11), background="#fafafa",
                                    state=tk.DISABLED)
        self.summary_text.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

    def _refresh_devices(self):
        try:
            self._devices = input_devices()
        except Exception:
            self._devices = []
        names = [f"[{i}] {name} ({host})" for i, name, host in self._devices]
        self.device_combo["values"] = names
        if names:
            try:
                default_in = sd.default.device[0]
                pos = next((k for k, (i, _, _) in enumerate(self._devices) if i == default_in), 0)
            except Exception:
                pos = 0
            self.device_combo.current(pos)

    def _current_device(self):
        sel = self.device_combo.current()
        if 0 <= sel < len(self._devices):
            return self._devices[sel][0]
        return None

    def toggle_record(self):
        if self.recorder is not None and self.recorder.recording:
            audio = self.recorder.stop()
            if self._rec_timer:
                self.root.after_cancel(self._rec_timer)
                self._rec_timer = None
            self.btn_record.config(text="● 开始录音")
            secs = len(audio) / self.recorder.samplerate
            peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
            if secs < analyzer.MIN_DURATION:
                self.status_var.set(f"录音太短（{secs:.1f} 秒），请至少录 {analyzer.MIN_DURATION} 秒")
                self.recorder = None
                return
            if peak < 1e-4:
                self.status_var.set(
                    f"本次录音几乎没有信号（峰值 {20*np.log10(peak+1e-10):.0f} dBFS）。"
                    "请用「测试麦克风」检查设备，或在上方下拉框更换输入设备。"
                )
                self.recorder = None
                return
            self.audio = audio
            self.audio_sr = self.recorder.samplerate
            self.rec_label.config(text=f"已录制 {secs:.1f} 秒（峰值 {peak*100:.0f}%）")
            self.recorder = None
            self.run_analysis()
        else:
            device = self._current_device()
            try:
                rec = Recorder(device=device)
                rec.start()
            except Exception as e:
                self.status_var.set(f"无法访问麦克风：{e}")
                return
            self.recorder = rec
            self._rec_start = time.time()
            self.btn_record.config(text="■ 停止并分析")
            self.status_var.set("录音中… 请对着麦克风正常说话（不要凑太近喷麦）")
            self._tick_rec()

    def _tick_rec(self):
        if not (self.recorder and self.recorder.recording):
            return
        secs = time.time() - self._rec_start
        self.rec_label.config(text=f"正在录音：{secs:.1f} 秒")
        level = min(1.0, self.recorder.level * 8)
        w = max(self.level_canvas.winfo_width(), 300)
        self.level_canvas.delete("all")
        color = "#2fa84f" if level > 0.18 else ("#d8a02a" if level > 0.05 else "#c0392b")
        self.level_canvas.create_rectangle(0, 0, max(3, level * w), 14, fill=color, width=0)
        db = 20 * np.log10(self.recorder.level + 1e-9)
        self.level_text.config(text=f"峰值 {db:5.1f} dBFS　" +
                                    ("良好" if level > 0.18 else ("偏小，建议靠近麦克风或换设备" if level > 0.05 else "几乎无信号！请检查系统麦克风权限/换设备")))
        self._rec_timer = self.root.after(120, self._tick_rec)

    def test_mic(self):
        device = self._current_device()
        self.status_var.set("正在测试麦克风（请说几句话，3 秒）…")

        def worker():
            peak = 0.0
            err = None
            rec = None
            try:
                rec = Recorder(device=device)
                rec.start()
                t0 = time.time()
                while time.time() - t0 < 3.0:
                    time.sleep(0.1)
                    peak = max(peak, rec.level)
                rec.stop()
            except Exception as e:
                err = str(e)
            self.root.after(0, self._test_done, peak, err)

        threading.Thread(target=worker, daemon=True).start()

    def _test_done(self, peak, err):
        if err:
            self.status_var.set(f"麦克风测试失败：{err}")
            return
        db = 20 * np.log10(peak + 1e-9)
        if peak > 0.01:
            self.status_var.set(f"✅ 麦克风工作正常（说话时峰值 {db:.0f} dBFS），可以直接录音分析了")
        elif peak > 1e-4:
            self.status_var.set(f"⚠️ 有微弱信号（{db:.0f} dBFS）但太小：请在系统声音设置中调高麦克风音量/加强，或靠近麦克风")
        else:
            self.status_var.set("❌ 完全无信号：请检查 Windows 设置→隐私→麦克风 是否允许桌面应用访问，并更换上方输入设备后重试")

    def open_file(self):
        path = filedialog.askopenfilename(
            title="选择音频文件",
            filetypes=[
                ("音频文件", "*.wav *.mp3 *.flac *.ogg *.m4a *.aac"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return
        self.audio = path
        self.audio_sr = None
        self.run_analysis()

    def run_analysis(self):
        self.status_var.set("分析中…")
        self.result_big.config(text="分析中…", fg="#888")
        src, sr = self.audio, self.audio_sr
        threading.Thread(target=self._worker, args=(src, sr), daemon=True).start()

    def _worker(self, src, sr):
        try:
            res = classifier.classify(analyzer.analyze(src, sr=sr))
        except Exception as e:
            res = {"error": str(e)}
        self.root.after(0, self._show_result, res)

    def _show_result(self, res):
        if "error" in res:
            self.status_var.set(f"出错：{res['error']}")
            self.result_big.config(text="分析失败", fg="#c0392b")
            return
        self.result = res
        f = res["features"]
        note = f.get("_pitch_note")
        base = f"完成（时长 {f['duration']} 秒，浊音占比 {f['voiced_ratio']*100:.0f}%，输入峰值 {f.get('input_peak_dbfs','-')} dBFS"
        if note:
            base += f"；{note}"
        base += "）"
        self.status_var.set(base)

        disguise = res["disguise"]
        if disguise is None:
            color = "#1a7a4a" if res["presented_gender"] == "男声" else "#a53d8f"
            big = f"{res['presented_gender']}"
            sub = f"置信度 {res['confidence']*100:.0f}%"
        else:
            color = "#c0392b"
            tag = "男伪女" if disguise["type"] == "male_to_female" else "女伪男"
            big = f"疑似伪音 · {tag}"
            sub = f"嫌疑度 {disguise['probability']*100:.0f}%"
        self.result_big.config(text=big + "　" + sub, fg=color)

        self.summary_text.config(state=tk.NORMAL)
        self.summary_text.delete("1.0", tk.END)
        for ln in res["summary"].split("\n"):
            self.summary_text.insert(tk.END, ln + "\n")
        if res["reasons"]:
            self.summary_text.insert(tk.END, "\n判别依据：\n", ("bold",))
            for r in res["reasons"]:
                self.summary_text.insert(tk.END, f"· {r}\n")
        self.summary_text.tag_config("bold", font=("Microsoft YaHei", 11, "bold"))
        self.summary_text.config(state=tk.DISABLED)

        self.draw_wave(res["waveform"], res.get("f0_track"), res.get("f0_times"))

    def draw_wave(self, y, f0=None, times=None):
        self.canvas.delete("all")
        self.canvas.update_idletasks()
        w = max(self.canvas.winfo_width(), 700)
        h = int(self.canvas["height"])
        mid = h // 3 * 2

        step = max(1, len(y) // w)
        n = len(y) // step
        seg = y[:n * step].reshape(n, step)
        env = np.max(np.abs(seg), axis=1) if len(seg) else np.zeros(1)
        env = np.clip(env / (env.max() + 1e-9), 0, 1)
        xs = np.linspace(0, w, len(env))
        pts = list(np.stack([xs, mid - env * (mid - 14)], axis=1).ravel())
        self.canvas.create_line(*pts, fill="#9aa7b8", width=1)

        if f0 is not None and times is not None:
            valid = ~np.isnan(f0)
            fv, tv = f0[valid], times[valid]
            if len(fv) > 1:
                lo, hi = 60.0, 400.0
                fy = mid + 18 + (h - mid - 30) * (1 - (np.clip(fv, lo, hi) - lo) / (hi - lo))
                fx = tv / (times[-1] + 1e-9) * w
                pts = list(np.stack([fx, fy], axis=1).ravel())
                color = "#c0392b" if (self.result or {}).get("disguise") else "#1f6fb2"
                self.canvas.create_line(*pts, fill=color, width=2, smooth=True)
                self.canvas.create_text(
                    8, h - 10, anchor=tk.W, text="下方曲线：音高轨迹（60–400 Hz）",
                    font=("Microsoft YaHei", 8), fill="#777",
                )


def main():
    root = tk.Tk()
    try:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
    except Exception:
        pass
    App(root).root.mainloop()


if __name__ == "__main__":
    main()
