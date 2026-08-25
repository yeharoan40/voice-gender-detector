import numpy as np
import sounddevice as sd


class Recorder:
    def __init__(self, samplerate=44100, channels=1, device=None):
        self.samplerate = samplerate
        self.channels = channels
        self.device = device
        self._chunks = []
        self._stream = None
        self.level = 0.0

    def start(self):
        if self._stream is not None:
            return
        self._chunks = []
        self.level = 0.0

        def cb(indata, frames, time_info, status):
            self._chunks.append(indata.copy())
            self.level = float(np.max(np.abs(indata)))

        self._stream = sd.InputStream(
            samplerate=self.samplerate,
            channels=self.channels,
            dtype="float32",
            callback=cb,
            device=self.device,
        )
        self._stream.start()

    def stop(self):
        if self._stream is None:
            return None
        self._stream.stop()
        self._stream.close()
        self._stream = None
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        data = np.concatenate(self._chunks, axis=0)
        return data.mean(axis=1)

    @property
    def recording(self):
        return self._stream is not None


def input_devices():
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append((i, d["name"], d.get("hostapi", "")))
    return out
