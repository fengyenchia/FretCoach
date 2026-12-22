"""Partitioned frequency-domain adaptive echo filter, one 20 ms block per update."""

import numpy as np


class EchoCanceller:
    def __init__(self, reference, rate):
        self.reference = reference
        self.n = round(rate * .02)
        self.previous = np.zeros(self.n, np.float32)
        self.history = np.zeros((12, self.n + 1), np.complex64)
        self.weights = np.zeros_like(self.history)
        self.power = np.zeros(self.n + 1)
        self.indices = np.arange(self.n) * 48000 / rate
        self.last = None
        self.buffer = np.zeros(13 * self.n, np.float32)
        self.frames = 0

    def acquire(self, mic, old_error):
        # Find a strong direct path and early reflections before fine adaptation.
        # Require high correlation so a live guitar cannot set the delay alone.
        import cv2
        n = self.n
        taps = np.zeros_like(self.history.real[:, :n])
        residual = mic.astype(np.float32)
        starts = []
        for threshold in (.65, .45, .45):
            corr = cv2.matchTemplate(self.buffer[:, None], residual[:, None], cv2.TM_CCORR_NORMED).ravel()
            start = int(np.argmax(np.abs(corr[1:]))) + 1
            if abs(corr[start]) < threshold:
                break
            if start in starts:
                break
            starts.append(start)
            segment = self.buffer[start:start+n]
            gain = np.dot(segment, residual) / (np.dot(segment, segment) + 1e-8)
            if abs(gain) > 4:
                break
            taps[divmod(12*n-start, n)] += gain
            residual = residual - gain * segment
        if not starts:
            return
        paths = np.stack([self.buffer[i:i+n] for i in starts], axis=1)
        gains = np.linalg.lstsq(paths, mic, rcond=.001)[0]
        if np.max(np.abs(gains)) > 4:
            return
        taps.fill(0)
        for i, gain in zip(starts, gains):
            taps[divmod(12*n-i, n)] = gain
        if np.mean((mic - paths @ gains)**2) < min(old_error, .15 * np.mean(mic**2)):
            self.weights[:] = np.fft.rfft(taps, n=2*n)


    def process(self, mic):
        # Pair sequential render/capture blocks. The filter learns the remaining
        # device delay and room reflections over 240 ms, including partial blocks.
        if len(mic) != self.n or not self.reference:
            return mic
        if self.last is None:
            self.last = self.reference[-1][0] - 1
        while self.reference and self.reference[0][0] <= self.last:
            self.reference.popleft()
        if not self.reference:
            return mic
        sequence, ref = self.reference.popleft()
        if sequence != self.last + 1:
            self.history.fill(0)
            self.previous.fill(0)
        self.last = sequence
        if len(ref) != self.n:
            ref = np.interp(self.indices, np.arange(len(ref)), ref)
        n = self.n
        self.buffer[:-n] = self.buffer[n:]
        self.buffer[-n:] = ref
        self.frames += 1
        self.history[1:] = self.history[:-1]
        self.history[0] = np.fft.rfft(np.concatenate((self.previous, ref)))
        self.previous = ref
        energy = np.sum(np.abs(self.history)**2, axis=0)
        if energy.max() < 1e-6:
            return mic
        estimate = np.fft.irfft(np.sum(self.history * self.weights, axis=0))[n:]
        error = mic - estimate
        # Slow adaptation when a nearby instrument dominates the microphone.
        predicted = np.mean(estimate**2)
        residual = np.mean(error**2)
        if residual < .025 * predicted:
            return np.zeros_like(mic)
        if self.frames % 5 == 0 and np.mean(mic**2) > 1e-8:
            self.acquire(mic, residual)
            return error.astype(np.float32) if residual < np.mean(mic**2) else mic
        mu = .65 if predicted < 1e-7 or residual < 2 * predicted else 0
        if not mu:
            return mic if residual > np.mean(mic**2) else error.astype(np.float32)
        self.power = np.maximum(.85 * self.power, energy)
        gradient = np.fft.rfft(np.pad(error, (n, 0))) / (self.power + .01)
        update = np.fft.irfft(self.history.conj() * gradient)
        update[:, n:] = 0
        self.weights += mu * np.fft.rfft(update)
        if residual > np.mean(mic**2):
            return mic
        return error.astype(np.float32)
