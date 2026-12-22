"""Check strummed audio against the chord shown in the current practice mode."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import time

import numpy as np

from echo_cancel import EchoCanceller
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
STRUM_CAPTURE_SECONDS = 0.45
MIN_SIGNAL_RMS = 0.0005
MIN_STRUM_LEVEL = 0.0006
MIN_STRUM_ATTACK = 0.0002


class ChordSpectrum:
    def __init__(self, sample_rate, samples):
        self.window = np.hanning(samples)
        self.fft_size = 1 << (4 * samples - 1).bit_length()
        frequencies = np.fft.rfftfreq(self.fft_size, 1 / sample_rate)
        self.band = (frequencies >= 65) & (frequencies <= 2000)
        frequencies = frequencies[self.band]
        self.frequencies = frequencies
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
        if np.sqrt(np.mean(centered ** 2)) < MIN_SIGNAL_RMS:
            return None, "收音音量太低"
        if np.mean(np.abs(samples) > 0.98) > 0.015:
            return None, "輸入音量過高或破音"
        spectrum = np.float32(np.abs(np.fft.rfft(centered * self.window, n=self.fft_size))[self.band])
        energy = np.linalg.norm(spectrum)
        peak = spectrum.max()
        if not energy:
            return None, "音高訊號太弱"
        fits = sorted((self.fit(spectrum, energy, peak, templates, bins) for templates, bins in self.tunings),
                      key=lambda fit: fit[0])
        error, chord = fits[0]
        if any(other is not None and other != chord and residual - error < 0.06 for residual, other in fits[1:]):
            return None, "和弦特徵太相近"
        if chord is None:
            chord = self.peak_chord(spectrum)
        if chord is None:
            return None, "和弦音不完整或雜音干擾"
        return chord, None

    def peak_chord(self, spectrum):
        """Fallback for uneven strums: rank chords independently of the requested chord."""
        peaks = np.flatnonzero((spectrum[1:-1] > spectrum[:-2]) &
                               (spectrum[1:-1] >= spectrum[2:])) + 1
        peaks = peaks[(self.frequencies[peaks] <= 700) &
                      (spectrum[peaks] > max(.055*spectrum.max(), 6*np.median(spectrum)))]
        midi = 69 + 12*np.log2(self.frequencies[peaks]/440)
        pitches = np.zeros(12)
        for note, strength in zip(midi, spectrum[peaks]):
            if abs(note-round(note)) <= .38:
                pc = round(note) % 12
                pitches[pc] = max(pitches[pc], strength)
        if not pitches.any():
            return None
        pitches /= pitches.max()
        ranked = []
        for chord, (notes, extra) in CHORD_BINS.items():
            if pitches[notes].min() < .09:
                continue
            score = pitches[notes].sum()/pitches.sum()
            if score >= .73 and pitches[extra].max() < .45:
                ranked.append((score, chord))
        ranked.sort(reverse=True)
        if not ranked or (len(ranked) > 1 and ranked[0][0]-ranked[1][0] < .07):
            return None
        return ranked[0][1]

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
        self.blocks_per_strum = round(STRUM_CAPTURE_SECONDS * sample_rate / block_size)
        self.reset()

    def reset(self):
        self.pending = []
        self.recent = deque(maxlen=5)
        self.previous_level = 0.0
        self.previous_attack = 0.0
        self.noise = 0.00015

    def onset(self, block):
        centered = block - block.mean()
        level = float(np.sqrt(np.mean(centered ** 2)))
        differences = np.diff(block)
        attack = float(np.sqrt(np.mean(differences ** 2)))
        # A new stroke can add a transient while earlier strings are still ringing.
        started = level > max(MIN_STRUM_LEVEL, 3.0 * self.noise) and (
            level > 1.65 * self.previous_level or attack > max(MIN_STRUM_ATTACK, 1.42 * self.previous_attack)
        )
        # Compare against 100 ms of history as well as the preceding block.
        # A soft sweep can rise gradually across several strings.
        if len(self.recent) == self.recent.maxlen:
            baseline, transient = np.median(self.recent, axis=0)
            started |= (level > max(MIN_STRUM_LEVEL, 3*self.noise, 1.32*baseline)
                        and attack > max(.00006, 1.22*transient))
        self.recent.append((level, attack))
        self.previous_level = level
        self.previous_attack = attack
        return started

    def feed(self, block):
        started = self.onset(block)
        if not self.pending and not started:
            level = float(np.std(block))
            self.noise = 0.97 * self.noise + 0.03 * min(level, self.noise * 2)
            return None
        self.pending.append(block)
        if len(self.pending) < self.blocks_per_strum:
            return None
        result = np.concatenate(self.pending)
        self.pending.clear()
        return result


class MicrophoneChordCheck:
    def __init__(self, audio_sink=None, reference=None):
        self.audio_sink = audio_sink
        self.blocks = deque(maxlen=48)
        self.strums = deque(maxlen=2)
        self.audio_history = deque(maxlen=200)
        self.scheduled = deque()
        self.scheduled_work = None
        self.scheduled_results = []
        self.input_level = 0.0
        self.stream = None
        self.worker = None
        self.analysis = None
        self.chord = None
        self.feedback = MIC_UNAVAILABLE
        self.result_count = 0
        self.last_match = None
        self.last_reason = None
        self.remainder = np.empty(0, dtype=np.float32)
        try:
            import sounddevice as sd
        except (ImportError, OSError):
            return
        try:
            rate = round(sd.query_devices(kind="input")["default_samplerate"])
            block_size = round(rate * 0.02)
            self.rate = rate
            self.echo = EchoCanceller(reference, rate) if reference is not None else None
            self.onsets = StrumDetector(rate, block_size)
            self.detector = StrumDetector(rate, block_size)
            self.stream = sd.InputStream(samplerate=rate, blocksize=block_size, channels=1, dtype="float32",
                                         callback=self.receive)
            self.stream.start()
            self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chord-audio")
            self.feedback = WAITING
        except (ValueError, sd.PortAudioError):
            self.close()

    def receive(self, samples, frames, timing, status):
        if status.input_overflow:
            self.input_level = 0.0
            self.blocks.append(None)
            return
        block = samples[:, 0].copy()
        end = time.perf_counter()
        if self.audio_sink is not None:
            self.audio_sink(block, end, self.rate)
        if self.echo is not None:
            block = self.echo.process(block)
        level = float(np.sqrt(np.mean(block * block)))
        self.input_level = max(level, self.input_level * 0.88)
        self.blocks.append(block)
        self.audio_history.append((end - len(block) / self.rate, block, self.onsets.onset(block)))

    def feedback_text(self):
        level_db = 20 * np.log10(max(self.input_level, 1e-6))
        level_percent = round(100 * max(0.0, min(1.0, (level_db + 60) / 40)))
        reason = f"：{self.last_reason}" if self.last_reason else ""
        return f"{self.feedback}{reason}（收音 {level_percent}%）"

    def reset_for_chord(self, chord):
        self.reset_scheduled()
        self.chord = chord
        self.blocks.clear()
        if hasattr(self, "detector"):
            self.detector.reset()
        self.clear_analysis()
        self.remainder = np.empty(0, dtype=np.float32)
        self.feedback = WAITING if self.stream is not None and self.stream.active else MIC_UNAVAILABLE
        self.last_match = None
        self.last_reason = None

    def poll(self, chord):
        if self.stream is None or not self.stream.active:
            return MIC_UNAVAILABLE
        if self.chord != chord:
            self.reset_for_chord(chord)
        for _ in range(len(self.blocks)):
            block = self.blocks.popleft()
            if block is None:
                self.detector.reset()
                self.clear_analysis()
                self.remainder = np.empty(0, dtype=np.float32)
                self.feedback = UNCERTAIN
                self.last_reason = "音訊資料中斷"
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
            heard, reason = self.analysis.result()
            self.analysis = None
            if heard == chord:
                self.feedback = "聲音符合和弦"
                self.last_match = True
                self.last_reason = None
            elif heard is not None and CHORD_PITCH_CLASSES[heard] - CHORD_PITCH_CLASSES[chord]:
                self.feedback = "聲音不符和弦"
                self.last_match = False
                self.last_reason = None
            else:
                self.feedback = UNCERTAIN
                self.last_match = None
                self.last_reason = reason or "和弦特徵不明確"
            self.result_count += 1
        if self.analysis is None and self.strums:
            samples = self.strums.popleft()
            self.analysis = self.worker.submit(self.classify, samples)
        return self.feedback_text()

    def poll_scheduled(self, events=()):
        """Judge exactly once per score target; free-play onset detection stays separate."""
        self.scheduled.extend(events)
        self.blocks.clear()
        self.scheduled_results = []
        if self.scheduled_work is not None and self.scheduled_work[1].done():
            target, future = self.scheduled_work
            try:
                heard, reason = future.result()
            except Exception:
                heard, reason = None, "音訊分析失敗"
            result = heard == target["chord"] if heard is not None else None
            self.scheduled_results.append((target, result, reason))
            self.feedback = ("聲音符合和弦" if result is True else
                             "聲音不符和弦" if result is False else UNCERTAIN)
            self.last_reason = reason
            self.scheduled_work = None
        now = time.perf_counter()
        if self.scheduled_work is None and self.scheduled and now >= self.scheduled[0]["end"] + self.scheduled[0].get("tail", 0):
            target = self.scheduled.popleft()
            if self.stream is None or not self.stream.active:
                self.scheduled_results.append((target, None, MIC_UNAVAILABLE))
            else:
                pieces = []
                attacks = []
                for start, block, attack in tuple(self.audio_history):
                    lo = max(0, round((target["start"] - start) * self.rate))
                    hi = min(len(block), round((target["end"] + target.get("tail", 0) - start) * self.rate))
                    if hi > lo:
                        if attack and target["start"] - .01 <= start < target["end"]:
                            attacks.append((abs(start - target["expected_at"]), sum(map(len, pieces))))
                        pieces.append(block[lo:hi])
                samples = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.float32)
                onset = min(attacks)[1] if attacks else None
                expected = (target["end"] - target["start"]) * self.rate
                if len(samples) < expected * 0.7:
                    self.scheduled_results.append((target, None, "音訊資料中斷"))
                elif onset is None:
                    self.feedback = "未偵測到刷弦"
                    self.last_reason = None
                    self.scheduled_results.append((target, "missing", "未偵測到刷弦"))
                elif len(samples) - onset < self.rate * .08:
                    self.scheduled_results.append((target, None, "起音後取樣不足"))
                else:
                    self.scheduled_work = target, self.worker.submit(self.classify_strum, samples[onset:])
        return self.feedback_text()

    @property
    def scheduled_pending(self):
        return bool(self.scheduled or self.scheduled_work)

    def reset_scheduled(self):
        self.scheduled.clear()
        if self.scheduled_work is not None:
            self.scheduled_work[1].cancel()
        self.scheduled_work = None
        self.scheduled_results = []
        self.audio_history.clear()

    def classify_strum(self, samples):
        # Vote across the attack and sustain without using the expected chord as a prior.
        size = round(.32 * self.rate)
        if len(samples) < size:
            return self.classify(samples)
        votes = Counter()
        reasons = Counter()
        for ms in (0, 120, 260, 420, 600, 800, 1000, 1200):
            start = round(ms * self.rate / 1000)
            if start + size > len(samples):
                break
            chord, reason = self.classify(samples[start:start+size])
            if chord:
                votes[chord] += 1
            else:
                reasons[reason] += 1
        if votes:
            chord, count = votes.most_common(1)[0]
            if count > sum(votes.values()) - count:
                return chord, None
            return None, "和弦特徵太相近"
        return None, reasons.most_common(1)[0][0]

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
