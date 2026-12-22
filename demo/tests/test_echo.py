import sys
from collections import deque
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backing_track import BackingTrack, stretch
from chord_audio import StrumDetector
from echo_cancel import EchoCanceller


class EchoTests(unittest.TestCase):
    def test_music_and_delayed_reflection_with_live_attack(self):
        path = Path(__file__).resolve().parents[1] / 'audio/xiao-shou-la-da-shou.mp3'
        x = stretch(path, 65, 48000)[4800000:5280000].mean(1) / 131072
        echo = np.roll(x, 2700)*.4 + np.roll(x, 3400)*.12
        guitar = np.zeros_like(x)
        t = np.arange(24000)/48000
        guitar[240000:264000] = .05*np.exp(-5*t)*np.sin(2*np.pi*220*t)
        q = deque()
        aec = EchoCanceller(q, 48000)
        detector = StrumDetector(48000, 960)
        hits, result = [], []
        mixed = (echo+guitar).astype("f")
        for i, block in enumerate(x.reshape(-1,960)):
            q.append((i, block))
            cleaned = aec.process(mixed[i*960:(i+1)*960])
            result.append(cleaned)
            if detector.onset(cleaned):
                hits.append(i)
        output = np.concatenate(result)
        self.assertLess(np.std(output[48000:240000]), .1*np.std(echo[48000:240000]))
        self.assertFalse([i for i in hits if 50 <= i < 250], hits)
        self.assertIn(250, hits)
        self.assertGreater(np.std(output[240000:264000]), .7*np.std(guitar[240000:264000]))

    def test_silent_reference_passes_direct_signal(self):
        mic = np.linspace(-.1,.1,882,dtype='f')
        q = deque([(0,np.zeros(960))])
        np.testing.assert_array_equal(EchoCanceller(q,44100).process(mic), mic)

    def test_muting_backing_preserves_click_and_reference(self):
        with patch('sounddevice.OutputStream'), patch.object(BackingTrack,'prepare'):
            track = BackingTrack()
            track.change_volume(-100)
            track.target = (np.ones((5000,2),dtype='int16')*5000, 0, 0, 0)
            out = np.empty((960,2),'f')
            with patch('backing_track.time.perf_counter', return_value=0):
                track._callback(out,960,None,None)
                track._callback(out,960,None,None)
                self.assertFalse(out.any())
                track.click = track.tones[0]
                track._callback(out,960,None,None)
                self.assertTrue(out.any())
                np.testing.assert_allclose(track.reference[-1][1],out[:,0])
            track.close()
