"""Check one strum at a time against the chords offered in single-chord practice."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from fretcoach import STRINGS


STANDARD_TUNING = (40, 45, 50, 55, 59, 64)  # MIDI notes, strings 6 to 1
CHORD_PITCH_CLASSES = {
    chord: frozenset((note + int(fret)) % 12 for note, fret in zip(STANDARD_TUNING, shape) if fret != "x")
    for chord, shape in STRINGS.items()
}
CHORD_BINS = {chord: (sorted(notes), sorted(set(range(12)) - notes))
              for chord, notes in CHORD_PITCH_CLASSES.items()}
WAITING = "等待刷弦"
UNCERTAIN = "聲音未確認"
MIC_UNAVAILABLE = "麥克風未開啟"


class ChordSpectrum:
    def __init__(self, sample_rate, samples):
        self.window = np.hanning(samples)
        self.fft_size = 1 << (4 * samples - 1).bit_length()
        frequencies = np.fft.rfftfreq(self.fft_size, 1 / sample_rate)
        self.band = (frequencies >= 65) & (frequencies <= 2000)
        frequencies = frequencies[self.band]
        self.notes = np.arange(min(STANDARD_TUNING), max(STANDARD_TUNING) + 4)
        self.tunings = tuple(self.make_templates(frequencies, sample_rate, samples, cents) for cents in (0, -25, 25))

    def make_templates(self, frequencies, sample_rate, samples, cents):
        fundamental = 440 * 2 ** ((self.notes - 69 + cents / 100) / 12)
        harmonics = fundamental[:, None] * np.arange(1, 8)
        widths = np.maximum(0.55 * sample_rate / samples, 0.012 * harmonics)
        distance = (frequencies - harmonics[:, :, None]) / widths[:, :, None]
        peaks = np.exp(-0.5 * distance ** 2)
        # Bright and soft plucks have different overtone levels. Fit each
        # candidate note as a whole before counting octaves as separate notes.
        weights = np.array([[1, .62, .43, .29, .20, .14, .10],
                            [1, .27, .16, .09, .05, .03, .02]])
        templates = np.einsum("nhf,ph->npf", peaks, weights)
        templates /= np.linalg.norm(templates, axis=2, keepdims=True)
        templates = np.float32(templates.reshape(-1, frequencies.size))
        fundamental_bins = np.abs(frequencies - fundamental[:, None]) <= widths[:, :1] * 1.5
        return templates, fundamental_bins

    def classify(self, samples):
        centered = samples - samples.mean()
        if np.sqrt(np.mean(centered ** 2)) < 0.002 or np.mean(np.abs(samples) > 0.98) > 0.015:
            return None
        spectrum = np.float32(np.abs(np.fft.rfft(centered * self.window, n=self.fft_size))[self.band])
        energy = np.linalg.norm(spectrum)
        peak = spectrum.max()
        if not energy:
            return None
        fits = sorted((self.fit(spectrum, energy, peak, templates, bins) for templates, bins in self.tunings),
                      key=lambda fit: fit[0])
        error, chord = fits[0]
        if any(other is not None and other != chord and residual - error < 0.06 for residual, other in fits[1:]):
            return None
        return chord

    def fit(self, spectrum, energy, peak, templates, fundamental_bins):
        residual = spectrum.copy()
        pitches = np.zeros(12, dtype=np.float32)
        used = np.zeros(len(self.notes), dtype=bool)
        for _ in range(8):
            scores = np.einsum("ij,j->i", templates, residual).reshape(-1, 2)
            fundamentals = np.max(np.where(fundamental_bins, residual, 0), axis=1)
            scores[used | (fundamentals < 0.08 * peak)] = 0
            chosen = int(scores.argmax())
            note, profile = divmod(chosen, 2)
            strength = scores[note, profile]
            if strength < energy * 0.085:
                break
            used[note] = True
            pitch = self.notes[note] % 12
            pitches[pitch] = max(pitches[pitch], strength)
            residual = np.maximum(residual - strength * templates[chosen], 0)
        error = np.linalg.norm(residual) / energy
        if not pitches.any() or error > 0.63:
            return error, None
        pitches /= pitches.max()
        # Require evidence for every chord tone, and reject substantial extra
        # notes or two plausible chords with almost the same support.
        ranked = sorted(
            ((pitches[notes].sum() / pitches.sum(), chord) for chord, (notes, extra) in CHORD_BINS.items()
             if pitches[notes].min() >= 0.12 and pitches[extra].max() < 0.30),
            reverse=True,
        )
        if not ranked or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.06):
            return error, None
        return error, ranked[0][1]


@lru_cache(maxsize=2)
def spectrum_for(sample_rate, samples):
    return ChordSpectrum(sample_rate, samples)


class StrumDetector:
    """Collect a short window after each rise in volume, ignoring ringing between attacks."""

    def __init__(self, sample_rate, block_size):
        self.block_size = block_size
        self.blocks_per_strum = round(0.22 * sample_rate / block_size)
        self.reset()

    def reset(self):
        self.pending = []
        self.previous_level = 0.0
        self.previous_attack = 0.0
        self.noise = 0.001

    def feed(self, block):
        centered = block - block.mean()
        level = float(np.sqrt(np.mean(centered ** 2)))
        differences = np.diff(block)
        attack = float(np.sqrt(np.mean(differences ** 2)))
        # A new stroke can add a transient while earlier strings are still ringing.
        started = level > max(0.003, 3.5 * self.noise) and (
            level > 1.65 * self.previous_level or attack > max(0.001, 1.42 * self.previous_attack)
        )
        self.previous_level = level
        self.previous_attack = attack
        if not self.pending and not started:
            self.noise = 0.97 * self.noise + 0.03 * min(level, self.noise * 2)
            return None
        self.pending.append(block)
        if len(self.pending) < self.blocks_per_strum:
            return None
        result = np.concatenate(self.pending)
        self.pending.clear()
        return result


class MicrophoneChordCheck:
    def __init__(self):
        self.blocks = deque(maxlen=48)
        self.strums = deque(maxlen=2)
        self.stream = None
        self.worker = None
        self.analysis = None
        self.chord = None
        self.feedback = MIC_UNAVAILABLE
        self.remainder = np.empty(0, dtype=np.float32)
        try:
            import sounddevice as sd
        except (ImportError, OSError):
            return
        try:
            rate = round(sd.query_devices(kind="input")["default_samplerate"])
            block_size = round(rate * 0.02)
            self.rate = rate
            self.detector = StrumDetector(rate, block_size)
            self.stream = sd.InputStream(samplerate=rate, blocksize=block_size, channels=1, dtype="float32",
                                         callback=self.receive)
            self.stream.start()
            self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chord-audio")
            self.feedback = WAITING
        except (ValueError, sd.PortAudioError):
            self.close()

    def receive(self, samples, frames, timing, status):
        self.blocks.append(None if status.input_overflow else samples[:, 0].copy())

    def poll(self, chord):
        if self.stream is None or not self.stream.active:
            return MIC_UNAVAILABLE
        if self.chord != chord:
            self.chord = chord
            self.blocks.clear()
            self.detector.reset()
            self.clear_analysis()
            self.remainder = np.empty(0, dtype=np.float32)
            self.feedback = WAITING
        for _ in range(len(self.blocks)):
            block = self.blocks.popleft()
            if block is None:
                self.detector.reset()
                self.clear_analysis()
                self.remainder = np.empty(0, dtype=np.float32)
                self.feedback = UNCERTAIN
                continue
            size = self.detector.block_size
            samples = np.concatenate((self.remainder, block)) if self.remainder.size else block
            end = len(samples) // size * size
            for start in range(0, end, size):
                result = self.detector.feed(samples[start:start + size])
                if result is not None:
                    self.strums.append(result)
            self.remainder = samples[end:]
        if self.analysis is not None and self.analysis.done():
            heard = self.analysis.result()
            self.analysis = None
            if heard == chord:
                self.feedback = "聲音符合和弦"
            elif heard is not None and CHORD_PITCH_CLASSES[heard] - CHORD_PITCH_CLASSES[chord]:
                self.feedback = "聲音不符和弦"
            else:
                self.feedback = UNCERTAIN
        if self.analysis is None and self.strums:
            samples = self.strums.popleft()
            self.analysis = self.worker.submit(self.classify, samples)
        return self.feedback

    def classify(self, samples):
        return spectrum_for(self.rate, len(samples)).classify(samples)

    def clear_analysis(self):
        self.strums.clear()
        if self.analysis is not None:
            self.analysis.cancel()
            self.analysis = None

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        self.clear_analysis()
        if self.worker is not None:
            self.worker.shutdown(wait=False, cancel_futures=True)
            self.worker = None
