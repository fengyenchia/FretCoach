import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chord_audio import MicrophoneChordCheck, StrumDetector


class StrumTests(unittest.TestCase):
    def test_soft_rise_over_ringing_strings(self):
        detector = StrumDetector(48000, 960)
        wave = np.sin(2*np.pi*300*np.arange(960)/48000)
        for _ in range(8):
            detector.onset(.01*wave)
        self.assertFalse(detector.onset(.01*wave))
        self.assertTrue(any(detector.onset(gain*wave) for gain in (.011, .013, .015, .017)))

    def test_staggered_strums_and_noise(self):
        mic = MicrophoneChordCheck.__new__(MicrophoneChordCheck)
        mic.rate = 48000
        t = np.arange(15360)/mic.rate
        noise = np.random.default_rng(22).normal(0, .002, len(t))
        self.assertIsNone(mic.classify_strum(noise)[0])
        for chord, notes in [('C', [48,52,55,60,64]), ('G', [43,47,50,55,59,67]),
                             ('Am', [45,52,57,60,64]), ('D', [50,57,62,66]),
                             ('Em', [40,47,52,55,59,64]), ('F', [53,57,60])]:
            x = noise.copy()
            for i, note in enumerate(notes):
                z = t-i*.014
                a = 2*np.pi*440*2**((note-69)/12)*z
                x += .04*(z>0)*np.exp(-5*z)*(np.sin(a)+.42*np.sin(2*a)+.2*np.sin(3*a))
            self.assertEqual(mic.classify_strum(x)[0], chord)
