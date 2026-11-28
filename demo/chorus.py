"""Score and practice controls for one pass through the chorus."""
from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate
from math import floor


TITLE = "小手拉大手"
MIN_BPM = 40
MAX_BPM = 110
DEFAULT_BPM = 60
# Suggested lyric cues for the practice score, one fragment per chord change.
# These cues follow practice steps and do not represent recording timestamps.
LYRIC_CUES = (
    ("給你我的手", "像溫柔野獸", "把自由交給", "草原的遼闊"),
    ("我們小手拉大手", "一起郊遊", "今天別", "想太多"),
    ("你是我的夢", "像北方的風", "吹著南方", "暖洋洋的哀愁"),
    ("我們小手拉大手", "今天加油", "向昨天", "揮揮", "手", ""),
)
LYRIC_STARTS = tuple(accumulate(map(len, LYRIC_CUES), initial=0))
BEGINNER_STRUM = ("↓", "·") * 4
STRUM = ("↓", "·", "↓", "↑", "·", "↑", "↓", "↑")
SPLIT_STRUM = ("↓", "·", "↓", "↑", "↓", "·", "↓", "↑")


@dataclass(frozen=True)
class Step:
    chord: str
    bar: int
    beat: int
    beats: int
    line: int


STEPS = (
    Step("C", 1, 0, 4, 0), Step("G", 2, 0, 4, 0),
    Step("Am", 3, 0, 4, 0), Step("Em", 4, 0, 4, 0),
    Step("F", 5, 0, 4, 1), Step("C", 6, 0, 4, 1),
    Step("D", 7, 0, 4, 1), Step("G", 8, 0, 4, 1),
    Step("C", 9, 0, 4, 2), Step("G", 10, 0, 4, 2),
    Step("Am", 11, 0, 4, 2), Step("Em", 12, 0, 4, 2),
    Step("F", 13, 0, 4, 3), Step("C", 14, 0, 4, 3),
    Step("F", 15, 0, 2, 3), Step("G", 15, 2, 2, 3),
    Step("C", 16, 0, 4, 3), Step("C", 17, 0, 4, 3),
)
BAR_COUNT = STEPS[-1].bar
START_BEATS = tuple((step.bar - 1) * 4 + step.beat for step in STEPS)
TOTAL_BEATS = BAR_COUNT * 4


class Practice:
    def __init__(self, mode: str, bpm: int = DEFAULT_BPM, strum: str = "beginner"):
        self.mode = mode
        self.bpm = bpm
        self.strum = strum
        self.reset()

    def reset(self):
        self.index = 0
        self.position = 0.0
        self.loop_since = None
        self.running_since = None
        self.last_beat = None
        self.complete = False

    @property
    def step(self):
        return STEPS[self.index]

    @property
    def upcoming(self):
        return STEPS[self.index + 1] if self.index + 1 < len(STEPS) else None

    @property
    def current_lyric(self):
        line = self.step.line
        return LYRIC_CUES[line][self.index - LYRIC_STARTS[line]]

    @property
    def rhythm(self):
        if self.strum == "beginner":
            return BEGINNER_STRUM
        return SPLIT_STRUM if self.step.beats == 2 else STRUM

    @property
    def chord_elapsed_beats(self):
        elapsed = self.position - START_BEATS[self.index]
        return max(0.0, min(elapsed, self.step.beats))

    @property
    def half_beat(self):
        if self.complete or self.position < 0:
            return None
        if self.mode == "manual" and self.loop_since is None:
            return None
        if self.mode == "slow" and self.running_since is None and self.last_beat is None:
            return None
        return floor(self.position * 2) % 8

    @property
    def strum_flash(self):
        slot = self.half_beat
        if slot is None or (self.mode == "slow" and self.running_since is None):
            return None
        stroke = self.rhythm[slot]
        within_slot = self.position - floor(self.position * 2) / 2
        flash_beats = min(0.35, 0.24 * self.bpm / 60)
        return stroke if stroke != "·" and within_slot < flash_beats else None

    def move(self, amount: int):
        index = self.index + amount
        if self.complete and amount < 0:
            index = len(STEPS) - 1
        self.index = max(0, min(index, len(STEPS) - 1))
        self.position = float(START_BEATS[self.index])
        self.loop_since = None
        self.running_since = None
        self.last_beat = None
        self.complete = index >= len(STEPS)

    def switch_mode(self):
        self.mode = "slow" if self.mode == "manual" else "manual"
        self.move(0)

    def change_bpm(self, delta: int, now: float):
        """Change speed at the last tick time, preserving its beat and any click it emitted."""
        bpm = max(MIN_BPM, min(MAX_BPM, self.bpm + delta))
        if bpm == self.bpm:
            return
        if self.mode == "manual" and self.loop_since is not None:
            elapsed = (now - self.loop_since) * self.bpm / 60
            self.loop_since = now - elapsed * 60 / bpm
        elif self.running_since is not None:
            self.running_since = now - self.position * 60 / bpm
        self.bpm = bpm

    def toggle_play(self, now: float):
        if self.complete:
            self.reset()
        if self.running_since is not None:
            self.tick(now)
            self.running_since = None
        else:
            if self.position == 0.0 and self.last_beat is None:
                self.position = -4.0
            self.running_since = now - self.position * 60 / self.bpm

    def tick(self, now: float) -> bool | None:
        """Update the clock. On a new beat, return whether to play the accent."""
        if self.mode == "manual":
            if not self.complete:
                if self.loop_since is None:
                    self.loop_since = now
                elapsed = round((now - self.loop_since) * self.bpm / 60, 6)
                self.position = START_BEATS[self.index] + elapsed % self.step.beats
                beat = floor(elapsed)
                if beat != self.last_beat:
                    self.last_beat = beat
                    return beat % self.step.beats == 0
            return None
        if self.running_since is None:
            return None
        self.position = round((now - self.running_since) * self.bpm / 60, 6)
        if self.position >= TOTAL_BEATS:
            self.index = len(STEPS) - 1
            self.complete = True
            self.running_since = None
            return None
        beat = floor(self.position)
        self.index = max(0, bisect_right(START_BEATS, beat) - 1)
        if beat != self.last_beat:
            self.last_beat = beat
            return beat % 4 == 0
        return None
