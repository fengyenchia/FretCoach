"""Score and timing for the chorus and full-song practice modes."""
import json
from bisect import bisect_right
from dataclasses import dataclass
from math import floor
from pathlib import Path


MIN_BPM = 60
MAX_BPM = 130
DEFAULT_BPM = 60
TRACKING_PAUSE_SECONDS = 0.35
# Suggested lyric cues for the practice score, one fragment per chord change.
# These cues follow practice steps and do not represent recording timestamps.
LYRIC_CUES = {
    "chorus_common": (
        "給你我的手", "像溫柔野獸", "把自由交給", "草原的遼闊",
        "我們小手拉大手", "一起郊遊", "今天別", "想太多",
        "你是我的夢", "像北方的風", "吹著南方", "暖洋洋的哀愁",
        "我們小手拉大手", "今天加油", "向昨天", "揮揮",
    ),
    "ending_1": ("手", ""),
}
BEGINNER_STRUM = ("↓", "·") * 4
STRUM = ("↓", "·", "↓", "↑", "·", "↑", "↓", "↑")
SPLIT_STRUM = ("↓", "·", "↓", "↑", "↓", "·", "↓", "↑")


@dataclass(frozen=True)
class PracticePreset:
    label: str
    mode: str | None
    strum: str = "beginner"
    bpm: int = DEFAULT_BPM
    chord: str | None = None


PRACTICE_PRESETS = {
    "beginner_manual": PracticePreset("入門下刷・手動換和弦", "manual"),
    "beginner_slow": PracticePreset("入門下刷・自動跟拍", "slow"),
    "standard_manual": PracticePreset("正式上下刷・手動換和弦", "manual", "standard"),
    "standard_slow": PracticePreset("正式上下刷・自動跟拍", "slow", "standard"),
    "single_d": PracticePreset("單獨練 D", None, chord="D"),
}


@dataclass(frozen=True)
class Step:
    chord: str
    bar: int
    beat: int
    beats: int
    section_label: str
    lyric: str


@dataclass(frozen=True)
class Arrangement:
    steps: tuple[Step, ...]
    start_beats: tuple[int, ...]
    bar_count: int

    @property
    def total_beats(self):
        return self.bar_count * 4


def build_arrangement(sections, section_order):
    steps = []
    bar_number = 0
    for section_id in section_order:
        section = sections[section_id]
        lyrics = iter(LYRIC_CUES.get(section_id, ()))
        for bar in section["bars"]:
            bar_number += 1
            beat = 0
            for event in bar:
                beats = event["beats"]
                if beats not in (2, 4):
                    raise ValueError(f"Unsupported duration in {section_id}, bar {bar_number}")
                steps.append(Step(event["chord"], bar_number, beat, beats, section["label"], next(lyrics, "")))
                beat += beats
            if beat != 4:
                raise ValueError(f"Expected four beats in {section_id}, bar {bar_number}")
    starts = tuple((step.bar - 1) * 4 + step.beat for step in steps)
    return Arrangement(tuple(steps), starts, bar_number)


SCORE_PATH = Path(__file__).with_name("scores") / "xiao-shou-la-da-shou.json"
_score = json.loads(SCORE_PATH.read_text(encoding="utf-8"))
TITLE = _score["title"]
ORIGINAL_BPM = _score.get("original_bpm")
ARRANGEMENTS = {
    scope: build_arrangement(_score["sections"], order)
    for scope, order in _score["arrangements"].items()
}

class Practice:
    def __init__(self, mode: str, bpm: int = DEFAULT_BPM, strum: str = "beginner", scope: str = "chorus"):
        self.mode = mode
        self.bpm = bpm
        self.strum = strum
        self.scope = ""
        self.set_scope(scope)

    def set_scope(self, scope: str):
        if scope not in ARRANGEMENTS:
            raise ValueError(f"Unknown practice scope: {scope}")
        if scope != self.scope:
            self.scope = scope
            self._arrangement = ARRANGEMENTS[scope]
            self.reset()

    def reset(self):
        self.index = 0
        self.position = 0.0
        self.loop_since = None
        self.running_since = None
        self.last_beat = None
        self.complete = False
        self.report_bpm = None
        self.fingering_results = {}
        self.sound_results = {}
        self.sound_reasons = {}
        self._last_scheduled_strum = None
        self._next_sound_event_id = 0
        self.report_saved_path = None
        self.tracking_losses = 0
        self.longest_loss = 0.0
        self.reset_tracking_observation()

    def reset_tracking_observation(self):
        self.tracking_seen = False
        self.tracking_lost_since = None

    @property
    def playing(self):
        return (not self.complete and self.position >= 0
                and (self.loop_since is not None if self.mode == "manual" else self.running_since is not None))

    def record_tracking(self, visible, now):
        if visible:
            self.tracking_seen = True
        elif self.tracking_seen:
            if self.tracking_lost_since is None:
                self.tracking_losses += 1
                self.tracking_lost_since = now
        if self.tracking_lost_since is not None:
            self.longest_loss = max(self.longest_loss, now - self.tracking_lost_since)
            if visible:
                self.tracking_lost_since = None

    @property
    def report(self):
        judged = len(self.fingering_results)
        correct = sum(self.fingering_results.values())
        return (correct, judged - correct, len(self._arrangement.steps) - judged,
                self.tracking_losses, round(self.longest_loss, 2))

    @property
    def sound_report(self):
        results = [result for segment in self.sound_results.values() for result in segment]
        return (sum(result is True for result in results),
                sum(result is False for result in results),
                sum(result is None for result in results),
                sum(result == "missing" for result in results), len(results))

    @property
    def report_details(self):
        return tuple(
            (step.bar, step.beat + 1, step.chord, self.fingering_results.get(index),
             tuple(self.sound_results.get(index, ())),
             tuple(self.sound_reasons.get(index, ())))
            for index, step in enumerate(self._arrangement.steps)
        )

    def record_sound_result(self, result, reason=None, *, index=None):
        index = self.index if index is None else index
        self.sound_results.setdefault(index, []).append(result)
        self.sound_reasons.setdefault(index, []).append(reason if result is None else None)

    def schedule_strums(self, now: float):
        """Schedule every crossed score slot, including slots crossed by a slow frame."""
        if not self.playing and not self.complete:
            return []
        manual = self.mode == "manual"
        position = ((now - self.loop_since) * self.bpm / 60 if manual and self.loop_since is not None
                    else self.position)
        last_slot = floor(position * 2)
        if not manual:
            last_slot = min(last_slot, self._arrangement.total_beats * 2 - 1)
        previous = self._last_scheduled_strum
        first_slot = 0 if previous is None else previous + 1
        events = []
        for absolute_slot in range(first_slot, last_slot + 1):
            if absolute_slot < 0:
                continue
            beat = absolute_slot / 2
            if manual:
                index = self.index
                slot = self.step.beat * 2 + absolute_slot % (self.step.beats * 2)
            else:
                index = max(0, bisect_right(self._arrangement.start_beats, beat) - 1)
                slot = absolute_slot % 8
            step = self._arrangement.steps[index]
            rhythm = BEGINNER_STRUM if self.strum == "beginner" else (
                SPLIT_STRUM if step.beats == 2 else STRUM)
            stroke = rhythm[slot]
            if stroke == "·":
                continue
            gap_beats = 1.0 if self.strum == "beginner" else 0.5
            window = min(0.45, gap_beats * 60 / self.bpm * 0.8)
            expected_at = now - (position - beat) * 60 / self.bpm
            events.append({"id": self._next_sound_event_id, "index": index,
                           "chord": step.chord, "stroke": stroke,
                           "expected_at": expected_at,
                           "start": expected_at - window * 0.35,
                           "end": expected_at + window * 0.65})
            self._next_sound_event_id += 1
        self._last_scheduled_strum = last_slot
        return events

    @property
    def step(self):
        return self._arrangement.steps[self.index]

    @property
    def upcoming(self):
        steps = self._arrangement.steps
        return steps[self.index + 1] if self.index + 1 < len(steps) else None

    @property
    def bar_count(self):
        return self._arrangement.bar_count

    @property
    def current_lyric(self):
        return self.step.lyric

    @property
    def rhythm(self):
        if self.strum == "beginner":
            return BEGINNER_STRUM
        return SPLIT_STRUM if self.step.beats == 2 else STRUM

    @property
    def chord_elapsed_beats(self):
        elapsed = self.position - self._arrangement.start_beats[self.index]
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
    def strum_sweep(self) -> tuple[str, float] | None:
        """Return the stroke and its progress within the brush cue."""
        slot = self.half_beat
        if slot is None or (self.mode == "slow" and self.running_since is None):
            return None
        stroke = self.rhythm[slot]
        if stroke == "·":
            return None
        # Use the half-beat phase so changing the tempo keeps the cue on the same string.
        return stroke, (self.position * 2) % 1.0

    @property
    def strum_flash(self):
        sweep = self.strum_sweep
        return sweep[0] if sweep is not None else None

    @property
    def fingering_preview(self) -> Step | None:
        """Cue the next chord from the third actual stroke of the current chord."""
        slot = self.half_beat
        if slot is None or (self.mode == "slow" and self.running_since is None):
            return None
        strokes = sum(stroke != "·" for stroke in self.rhythm[self.step.beat * 2:slot + 1])
        return self.upcoming if strokes >= 3 else None

    def move(self, amount: int):
        length = len(self._arrangement.steps)
        index = self.index + amount
        if self.complete and amount < 0:
            index = length - 1
        self.index = max(0, min(index, length - 1))
        self.position = float(self._arrangement.start_beats[self.index])
        self.loop_since = None
        self.running_since = None
        self.last_beat = None
        self._last_scheduled_strum = None
        self.complete = index >= length
        if self.complete:
            self.report_bpm = self.bpm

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
                self.position = self._arrangement.start_beats[self.index] + elapsed % self.step.beats
                beat = floor(elapsed)
                if beat != self.last_beat:
                    self.last_beat = beat
                    return beat % self.step.beats == 0
            return None
        if self.running_since is None:
            return None
        self.position = round((now - self.running_since) * self.bpm / 60, 6)
        if self.position >= self._arrangement.total_beats:
            self.index = len(self._arrangement.steps) - 1
            self.complete = True
            self.report_bpm = self.bpm
            self.running_since = None
            return None
        beat = floor(self.position)
        self.index = max(0, bisect_right(self._arrangement.start_beats, beat) - 1)
        if beat != self.last_beat:
            self.last_beat = beat
            return beat % 4 == 0
        return None
