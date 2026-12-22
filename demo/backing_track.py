"""Pitch-preserving backing track with a continuous audio-device sample clock."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time

import numpy as np

from chorus import DEFAULT_BPM, ORIGINAL_BPM, _score


def stretch(path, bpm, rate):
    import imageio_ffmpeg
    speed = bpm / ORIGINAL_BPM
    # atempo accepts ratios >= 0.5. Split lower speeds into two stages.
    filters = f'atempo={speed}' if speed >= .5 else f'atempo=0.5,atempo={speed * 2}'
    raw = subprocess.check_output([
        imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-nostdin', '-i', str(path),
        '-vn', '-af', filters, '-ar', str(rate), '-ac', '2', '-f', 's16le', '-'])
    return np.frombuffer(raw, dtype='<i2').reshape(-1, 2)


class BackingTrack:
    def __init__(self, bpm=DEFAULT_BPM):
        self.stream = self.target = self.cursor = self.source = None
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.settings = _score['recording']
        self.path = Path(__file__).parent / self.settings['file']
        self.rate = 48000
        self.volume = round(self.settings['volume'] * 100)
        self.gain = self.volume / 3276800
        self.reference = deque(maxlen=16)
        self.sequence = 0
        self.level = 0.
        self.ramp = np.linspace(0, 1, 240, dtype=np.float32)[:, None]
        self.click = None
        t = np.arange(1824) / self.rate
        self.tones = [(.12 * np.sin(2 * np.pi * hz * t) * np.hanning(len(t))).astype(np.float32)
                      for hz in (840, 1240)]
        self.pending = None
        self.bpm = None
        self.error = None
        try:
            import sounddevice as sd
            self.prepare(bpm)
            self.stream = sd.OutputStream(samplerate=self.rate, channels=2, blocksize=960,
                                          dtype='float32', callback=self._callback)
            self.stream.start()
        except Exception as exc:
            self.error = str(exc)
            print('背景音樂無法播放：', exc)
            self.close()

    def change_volume(self, delta):
        if delta == 5 and self.volume < 5:
            self.volume = 1 if self.volume == 0 else 5
        elif delta == -5 and self.volume == 5:
            self.volume = 1
        else:
            self.volume = min(100, max(0, self.volume + delta))

    def prepare(self, bpm):
        if bpm != self.bpm:
            if self.pending:
                self.pending.cancel()
            self.pending = self.worker.submit(stretch, self.path, bpm, self.rate)
            self.bpm = bpm

    def sync(self, practice):
        if practice is None or self.error:
            self.target = None
            return
        self.prepare(practice.bpm)
        lead = practice.scope == 'chorus' and practice.running_since is not None
        if not self.pending.done() or not (practice.playing or lead):
            self.target = None
            return
        try:
            samples = self.pending.result()
        except Exception as exc:
            self.error = str(exc)
            self.target = None
            print('背景音樂無法變速：', exc)
            return
        offset = self.settings['scope_start_seconds'][practice.scope] * ORIGINAL_BPM / practice.bpm
        loop = base = 0
        if practice.mode == 'slow':
            origin = practice.running_since - offset
        else:
            start = (practice.step.bar - 1) * 4 + practice.step.beat
            base = offset + start * 60 / practice.bpm
            loop = practice.step.beats * 60 / practice.bpm
            origin = practice.loop_since - base
        self.target = samples, origin, loop, base

    def _callback(self, outdata, frames, timing, status):
        self._music(outdata, frames)
        tone = self.click
        if tone is not None:
            n = min(frames, len(tone))
            outdata[:n] += tone[:n, None]
            if self.click is tone:
                self.click = tone[n:] if n < len(tone) else None

        np.clip(outdata, -1, 1, out=outdata)
        self.sequence += 1
        self.reference.append((self.sequence, outdata.mean(axis=1)))

    def _music(self, outdata, frames):
        outdata.fill(0)
        target = self.target
        if target is None and self.source is None:
            return
        if target is not None:
            samples, origin, loop, base = target
            elapsed = time.perf_counter() - origin
            if loop:
                elapsed = base + (elapsed - base) % loop
            expected = round(elapsed * self.rate)
            if self.source is not samples or abs(expected - self.cursor) > self.rate * .08:
                self.source, self.cursor = samples, max(0, expected)
                self.level = 0.
        block = self.source[self.cursor:self.cursor + frames]
        np.multiply(block, self.gain, out=outdata[:len(block)])
        goal = self.volume / 3276800
        if self.gain != goal:
            outdata[:len(block)] = block * np.linspace(self.gain, goal, len(block))[:, None]
            self.gain = goal
        self.cursor += frames
        if target is None or not self.level:
            n = min(frames, len(self.ramp))
            outdata[:n] *= self.ramp[:n] if target else self.ramp[::-1][:n]
            self.level = float(target is not None)
            if target is None:
                outdata[n:] = 0
                self.source = None

    def close(self):
        self.target = None
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.worker.shutdown(wait=False, cancel_futures=True)
