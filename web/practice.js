/** Score and timing shared by the browser practice modes. All times are in seconds. */

export const MIN_BPM = 40;
export const MAX_BPM = 130;
export const DEFAULT_BPM = 60;

export const CHORDS = {
  C: { shape: "x32010", fingers: { index: [2, 1], middle: [4, 2], ring: [5, 3] } },
  G: { shape: "320003", fingers: { index: [5, 2], middle: [6, 3], ring: [1, 3] } },
  D: { shape: "xx0232", fingers: { index: [3, 2], middle: [1, 2], ring: [2, 3] } },
  A: { shape: "x02220", fingers: { index: [4, 2], middle: [3, 2], ring: [2, 2] } },
  E: { shape: "022100", fingers: { index: [3, 1], middle: [5, 2], ring: [4, 2] } },
  Am: { shape: "x02210", fingers: { index: [2, 1], middle: [4, 2], ring: [3, 2] } },
  Em: { shape: "022000", fingers: { middle: [5, 2], ring: [4, 2] } },
  Dm: { shape: "xx0231", fingers: { index: [1, 1], middle: [3, 2], ring: [2, 3] } },
  F: { shape: "xx321x", fingers: { index: [2, 1], middle: [3, 2], ring: [4, 3] } },
  D7: { shape: "xx0212", fingers: { index: [2, 1], middle: [3, 2], ring: [1, 2] } },
};

function preset(label, mode, options = {}) {
  return { label, mode, strum: "beginner", bpm: DEFAULT_BPM, guitar: "steel", mute: false, chord: null, ...options };
}

export const PRESETS = {
  beginner_manual: preset("入門下刷・手動換和弦", "manual"),
  beginner_slow: preset("入門下刷・自動跟拍", "slow"),
  standard_manual: preset("正式上下刷・手動換和弦", "manual", { strum: "standard" }),
  standard_slow: preset("正式上下刷・自動跟拍", "slow", { strum: "standard" }),
  classical_mute: preset("古典吉他靜音跟拍", "slow", { guitar: "classical", mute: true }),
  single_d: preset("單獨練 D", null, { chord: "D" }),
};

// One lyric cue per chord change in the practice arrangement.
const LYRIC_CUES = {
  chorus_common: [
    "給你我的手", "像溫柔野獸", "把自由交給", "草原的遼闊",
    "我們小手拉大手", "一起郊遊", "今天別", "想太多",
    "你是我的夢", "像北方的風", "吹著南方", "暖洋洋的哀愁",
    "我們小手拉大手", "今天加油", "向昨天", "揮揮",
  ],
  ending_1: ["手", ""],
};
const BEGINNER_STRUM = Object.freeze(["↓", "·", "↓", "·", "↓", "·", "↓", "·"]);
const STRUM = Object.freeze(["↓", "·", "↓", "↑", "·", "↑", "↓", "↑"]);
const SPLIT_STRUM = Object.freeze(["↓", "·", "↓", "↑", "↓", "·", "↓", "↑"]);
const BEATS_PER_BAR = 4;

function buildArrangement(score, scope) {
  const sectionOrder = score.arrangements[scope];
  if (!Array.isArray(sectionOrder) || !sectionOrder.length) {
    throw new RangeError(`Unknown or empty practice scope: ${scope}`);
  }
  const steps = [];
  const startBeats = [];
  let barCount = 0;
  for (const id of sectionOrder) {
    const section = score.sections[id];
    if (!section) throw new RangeError(`Unknown score section: ${id}`);
    const cues = LYRIC_CUES[id] ?? [];
    let cue = 0;
    for (const measure of section.bars) {
      barCount += 1;
      let beat = 0;
      for (const event of measure) {
        if (event.beats !== 2 && event.beats !== 4) {
          throw new RangeError(`Unsupported duration in ${id}, bar ${barCount}`);
        }
        if (!Object.hasOwn(CHORDS, event.chord)) {
          throw new RangeError(`Unsupported chord in ${id}, bar ${barCount}: ${event.chord}`);
        }
        startBeats.push((barCount - 1) * BEATS_PER_BAR + beat);
        steps.push({
          chord: event.chord,
          bar: barCount,
          beat,
          beats: event.beats,
          sectionLabel: section.label,
          sourceMark: event.source_mark ?? null,
          lyric: cues[cue++] ?? "",
        });
        beat += event.beats;
      }
      if (beat !== BEATS_PER_BAR) {
        throw new RangeError(`Expected four beats in ${id}, bar ${barCount}`);
      }
    }
  }
  if (!steps.length) throw new RangeError(`No practice steps for scope: ${scope}`);
  return { steps, startBeats, barCount };
}

function clampBpm(bpm) {
  if (!Number.isFinite(bpm)) throw new RangeError("Tempo must be a finite number");
  return Math.max(MIN_BPM, Math.min(MAX_BPM, Math.round(bpm)));
}

function elapsedBeats(now, since, bpm) {
  return Math.round((now - since) * bpm / 60 * 1e6) / 1e6;
}

function stepIndexAtBeat(starts, beat) {
  let low = 0;
  let high = starts.length;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (starts[middle] <= beat) low = middle + 1;
    else high = middle;
  }
  return Math.max(0, low - 1);
}

export class Practice {
  constructor(score, { mode = "manual", bpm = DEFAULT_BPM, strum = "beginner", scope = "chorus" } = {}) {
    this.score = score;
    this.mode = mode;
    this.bpm = clampBpm(bpm);
    this.strum = strum;
    this.setScope(scope);
  }

  setScope(scope) {
    if (scope === this.scope) return;
    this.arrangement = buildArrangement(this.score, scope);
    this.scope = scope;
    this.reset();
  }

  reset() {
    this.index = 0;
    this.position = 0;
    this.loopSince = null;
    this.runningSince = null;
    this.lastBeat = null;
    this.complete = false;
  }

  get step() {
    return this.arrangement.steps[this.index];
  }

  get upcoming() {
    return this.arrangement.steps[this.index + 1] ?? null;
  }

  get barCount() {
    return this.arrangement.barCount;
  }

  get rhythm() {
    if (this.strum === "beginner") return BEGINNER_STRUM;
    return this.step.beats === 2 ? SPLIT_STRUM : STRUM;
  }

  get chordElapsedBeats() {
    const elapsed = this.position - this.arrangement.startBeats[this.index];
    return Math.max(0, Math.min(elapsed, this.step.beats));
  }

  get halfBeat() {
    if (this.complete || this.position < 0) return null;
    if (this.mode === "manual" && this.loopSince === null) return null;
    if (this.mode === "slow" && this.runningSince === null && this.lastBeat === null) return null;
    return Math.floor(this.position * 2) % (BEATS_PER_BAR * 2);
  }

  get strumSweep() {
    const slot = this.halfBeat;
    if (slot === null || (this.mode === "slow" && this.runningSince === null)) return null;
    const stroke = this.rhythm[slot];
    if (stroke === "·") return null;
    return [stroke, (this.position * 2) % 1];
  }

  move(amount) {
    const length = this.arrangement.steps.length;
    const index = this.complete && amount < 0 ? length - 1 : this.index + amount;
    this.index = Math.max(0, Math.min(index, length - 1));
    this.position = this.arrangement.startBeats[this.index];
    this.loopSince = null;
    this.runningSince = null;
    this.lastBeat = null;
    this.complete = index >= length;
  }

  switchMode() {
    this.mode = this.mode === "manual" ? "slow" : "manual";
    this.move(0);
  }

  setBpm(bpm, now) {
    bpm = clampBpm(bpm);
    if (bpm === this.bpm) return;
    if (this.mode === "manual" && this.loopSince !== null) {
      const elapsed = (now - this.loopSince) * this.bpm / 60;
      this.loopSince = now - elapsed * 60 / bpm;
    } else if (this.runningSince !== null) {
      this.runningSince = now - this.position * 60 / bpm;
    }
    this.bpm = bpm;
  }

  togglePlay(now) {
    if (this.complete) this.reset();
    if (this.runningSince !== null) {
      this.tick(now);
      this.runningSince = null;
    } else {
      if (this.position === 0 && this.lastBeat === null) this.position = -BEATS_PER_BAR;
      this.runningSince = now - this.position * 60 / this.bpm;
    }
  }

  tick(now) {
    if (this.mode === "manual") {
      if (this.complete) return null;
      if (this.loopSince === null) this.loopSince = now;
      const elapsed = elapsedBeats(now, this.loopSince, this.bpm);
      this.position = this.arrangement.startBeats[this.index] + elapsed % this.step.beats;
      return this.clickAtBeat(Math.floor(elapsed), this.step.beats);
    }
    if (this.runningSince === null) return null;
    this.position = elapsedBeats(now, this.runningSince, this.bpm);
    if (this.position >= this.barCount * BEATS_PER_BAR) {
      this.index = this.arrangement.steps.length - 1;
      this.complete = true;
      this.runningSince = null;
      return null;
    }
    const beat = Math.floor(this.position);
    this.index = stepIndexAtBeat(this.arrangement.startBeats, beat);
    return this.clickAtBeat(beat, BEATS_PER_BAR);
  }

  clickAtBeat(beat, cycle) {
    if (beat === this.lastBeat) return null;
    this.lastBeat = beat;
    return beat % cycle === 0;
  }
}
