import {CameraPractice} from "./camera.js";
import {drawChordDiagram} from "./overlay.js";
import {CHORDS, MAX_BPM, MIN_BPM, PRESETS, Practice} from "./practice.js";

const byId = (id) => document.getElementById(id);
const camera = new CameraPractice(byId("video"), byId("canvas"));
const now = () => performance.now() / 1000;
const scopeButtons = {"chorus": byId("scope-chorus"), "full_song": byId("scope-full_song")};
const shortcutChords = ["C", "G", "Am", "Em", "F", "D"];
const mode = byId("mode");
const bpm = byId("bpm");
const action = byId("action");
const mute = byId("mute");
const feedback = byId("feedback");
const toast = byId("toast");
const fullscreen = byId("fullscreen");
const calibration = byId("calibrate");
const cameraToggle = byId("camera-toggle");
const cameraStart = byId("camera-start");

let practice;
let audio;
let muted = false;
let singleChord = null;
let currentDiagram;
let nextDiagram;
let rhythmKey = "";
let progressKey = "";
let lostAt = null;
let toastTimer;

function setText(element, value) {
    if (element.textContent !== value) element.textContent = value;
}

function showToast(message) {
    setText(toast, message);
    toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toast.hidden = true; }, 4200);
}

function enableAudio() {
    try {
        audio ??= new AudioContext();
        if (audio.state === "suspended") void audio.resume().catch(() => {});
    } catch {
        // The timing display also works without audio.
    }
}

function clickBeat(accent) {
    if (muted || audio?.state !== "running") return;
    const at = audio.currentTime;
    const oscillator = audio.createOscillator();
    const gain = audio.createGain();
    oscillator.frequency.value = accent ? 1240 : 840;
    gain.gain.setValueAtTime(accent ? 0.14 : 0.09, at);
    gain.gain.exponentialRampToValueAtTime(0.001, at + 0.045);
    oscillator.connect(gain).connect(audio.destination);
    oscillator.start(at);
    oscillator.stop(at + 0.05);
}

function updateTempo() {
    if (document.activeElement !== bpm) bpm.value = practice.bpm;
    byId("bpm-down").disabled = practice.bpm <= MIN_BPM;
    byId("bpm-up").disabled = practice.bpm >= MAX_BPM;
}

function setBpm(value) {
    if (Number.isFinite(value)) practice.setBpm(value, now());
    bpm.value = practice.bpm;
    updateTempo();
}

function setPreset(preset) {
    enableAudio();
    singleChord = preset.chord;
    muted = preset.mute;
    mute.setAttribute("aria-pressed", String(muted));
    camera.setGuitar(preset.guitar);
    camera.resetFingers();
    if (preset.mode) {
        practice.mode = preset.mode;
        practice.strum = preset.strum;
        if (practice.complete) practice.reset();
        else practice.move(0);
        setBpm(preset.bpm);
    }
    byId("song-controls").hidden = Boolean(singleChord);
    byId("song-meta").hidden = Boolean(singleChord);
    byId("single-chords").hidden = !singleChord;
}

function selectSingle(chord) {
    if (singleChord && singleChord !== chord) {
        singleChord = chord;
        camera.resetFingers();
    }
}

function actionPressed() {
    if (!practice || singleChord || camera.calibration) return;
    enableAudio();
    if (practice.mode === "manual") {
        if (practice.complete) practice.reset();
        else practice.move(1);
    }
    else if (camera.tracker && !camera.board && practice.runningSince === null) {
        showToast("琴頸回到畫面後，再開始跟拍。");
    } else practice.togglePlay(now());
    camera.resetFingers();
}

function toggleCalibration() {
    if (camera.calibration) {
        camera.cancelCalibration();
        return;
    }
    if (camera.startCalibration()) {
        if (practice.mode === "slow" && practice.runningSince !== null) practice.togglePlay(now());
        enableAudio();
    }
}

function updateCameraView(chord) {
    const streaming = Boolean(camera.stream && camera.video.readyState >= 2);
    byId("camera-empty").hidden = streaming;
    cameraToggle.disabled = cameraStart.disabled = camera.loading;
    setText(cameraToggle, camera.stream ? "關閉攝影機" : "開啟攝影機");
    calibration.disabled = !streaming || !camera.cv;
    setText(calibration, camera.calibration ? "取消校正" : "校正指板");
    byId("stage").dataset.calibrating = String(Boolean(camera.calibration));
    setText(byId("tracker-status"), camera.status);
    setText(byId("calibration-status"), camera.calibrationText);
    setText(feedback, camera.feedback(chord) || (
        camera.cameraNotice || (streaming && camera.cv && !camera.tracker && !camera.calibration
            ? "按「校正指板」，依序點琴枕和第 5 格品絲。"
            : "")
    ));
}

function updateRhythm() {
    const rhythm = byId("rhythm");
    const key = practice.rhythm.join("");
    if (key !== rhythmKey) {
        rhythmKey = key;
        rhythm.replaceChildren(...practice.rhythm.map((stroke, index) => {
            const step = document.createElement("div");
            const direction = document.createElement("span");
            const count = document.createElement("span");
            step.className = "rhythm-step";
            direction.className = "rhythm-stroke";
            count.className = "rhythm-count";
            direction.textContent = stroke;
            count.textContent = index % 2 ? "&" : String(Math.floor(index / 2) + 1);
            step.append(direction, count);
            return step;
        }));
    }
    for (const [index, item] of [...rhythm.children].entries()) {
        item.classList.toggle("active", index === practice.halfBeat);
        item.classList.toggle("striking", index === practice.halfBeat && Boolean(practice.strumSweep));
    }
}

function updateProgress(step) {
    const progress = byId("progress");
    const key = `${step.beat}:${step.beats}`;
    if (key !== progressKey) {
        progressKey = key;
        progress.replaceChildren(...Array.from({length: step.beats}, (_, index) => {
            const item = document.createElement("span");
            item.className = "progress-segment";
            item.textContent = String(step.beat + index + 1);
            return item;
        }));
    }
    for (const [index, item] of [...progress.children].entries()) {
        const filled = Math.max(0, Math.min(1, practice.chordElapsedBeats - index));
        item.style.setProperty("--fill", `${100 * filled}%`);
        item.classList.toggle("complete", filled === 1);
        item.classList.toggle("active", practice.halfBeat !== null && Math.floor(practice.chordElapsedBeats) === index);
    }
}

function updatePracticeView() {
    const step = practice.step;
    const chord = singleChord || step.chord;
    const next = singleChord ? null : practice.upcoming?.chord ?? null;
    setText(byId("current-chord"), chord);
    setText(byId("next-chord"), next ?? "結束");
    if (currentDiagram !== chord) {
        currentDiagram = chord;
        drawChordDiagram(byId("current-diagram"), CHORDS[chord], true);
    }
    if (nextDiagram !== next) {
        nextDiagram = next;
        drawChordDiagram(byId("next-diagram"), CHORDS[next], false);
    }
    if (singleChord) {
        for (const button of byId("single-chords").children) {
            button.setAttribute("aria-pressed", String(button.dataset.chord === chord));
        }
        setText(byId("lyric"), "");
        setText(byId("mode-status"), "單一和弦");
        return;
    }
    updateTempo();
    for (const [scope, button] of Object.entries(scopeButtons)) {
        button.setAttribute("aria-pressed", String(practice.scope === scope));
    }
    const split = step.beats === 2 ? ` · 第 ${step.beat + 1}–${step.beat + 2} 拍` : "";
    setText(byId("bar-counter"), `第 ${step.bar} / ${practice.barCount} 小節${split}`);
    setText(byId("lyric"), step.lyric || (practice.scope === "full_song" ? step.sectionLabel : ""));
    const slow = practice.mode === "slow";
    const playing = practice.runningSince !== null;
    setText(action, practice.complete ? "再練一次"
        : slow ? playing ? "暫停" : practice.position ? "繼續" : "開始跟拍"
        : next ? "下一個和弦" : "完成");
    const status = practice.complete ? "練習完成"
        : slow && playing && practice.position < 0 ? `預備拍 ${5 + Math.floor(practice.position)} / 4`
        : slow && playing ? "跟拍中"
        : slow ? "慢速跟拍" : "手動練習";
    setText(byId("mode-status"), status);
    updateRhythm();
    updateProgress(step);
}

function render(timeMs) {
    const seconds = timeMs / 1000;
    if (!singleChord && !camera.calibration) {
        const click = practice.tick(seconds);
        if (click !== null) clickBeat(click);
    }
    const chord = CHORDS[singleChord || practice.step.chord];
    camera.render(timeMs, chord, singleChord ? null : practice.strumSweep);
    if (camera.tracker && !camera.board && !camera.calibration) {
        lostAt ??= seconds;
        if (!singleChord && practice.mode === "slow" && practice.runningSince !== null && seconds - lostAt > 0.35) {
            practice.togglePlay(seconds);
        }
    } else lostAt = null;
    updateCameraView(chord);
    updatePracticeView();
    requestAnimationFrame(render);
}

function initializeControls() {
    cameraStart.addEventListener("click", () => { enableAudio(); void camera.start(); });
    cameraToggle.addEventListener("click", () => {
        enableAudio();
        if (camera.stream) camera.stop();
        else void camera.start();
    });
    calibration.addEventListener("click", toggleCalibration);
    camera.canvas.addEventListener("pointerup", (event) => {
        if (camera.placeCalibration(event) && !singleChord && practice.mode === "manual" && !practice.complete) {
            practice.move(0);
        }
    });
    byId("mirror").addEventListener("click", () => {
        camera.flip();
        byId("mirror").setAttribute("aria-pressed", String(camera.mirror));
    });
    fullscreen.addEventListener("click", async () => {
        try {
            if (document.fullscreenElement) await document.exitFullscreen();
            else await document.documentElement.requestFullscreen();
        } catch {
            showToast("這個瀏覽器目前無法進入全螢幕。");
        }
    });
    document.addEventListener("fullscreenchange", () => {
        setText(fullscreen, document.fullscreenElement ? "退出全螢幕" : "全螢幕");
    });
    action.addEventListener("click", actionPressed);
    byId("restart").addEventListener("click", () => { enableAudio(); practice.reset(); });
    mute.addEventListener("click", () => {
        muted = !muted;
        if (!muted) enableAudio();
        mute.setAttribute("aria-pressed", String(muted));
    });
    mode.addEventListener("change", () => setPreset(PRESETS[mode.value]));
    for (const [scope, button] of Object.entries(scopeButtons)) {
        button.addEventListener("click", () => { enableAudio(); practice.setScope(scope); });
    }
    byId("bpm-down").addEventListener("click", () => setBpm(practice.bpm - 5));
    byId("bpm-up").addEventListener("click", () => setBpm(practice.bpm + 5));
    bpm.addEventListener("change", () => setBpm(bpm.valueAsNumber));
    for (const chord of Object.keys(CHORDS)) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "button";
        button.dataset.chord = chord;
        button.textContent = chord;
        button.addEventListener("click", () => selectSingle(chord));
        byId("single-chords").append(button);
    }
    window.addEventListener("keydown", (event) => {
        if (event.target.matches?.("input, select, button, textarea") || event.repeat) return;
        if (event.code === "Space") {
            event.preventDefault();
            actionPressed();
        } else if (event.key.toLowerCase() === "c") toggleCalibration();
        else if (event.key === "Escape" && camera.calibration) camera.cancelCalibration();
        else if (singleChord && shortcutChords[Number(event.key) - 1]) {
            selectSingle(shortcutChords[Number(event.key) - 1]);
        }
    });
    window.addEventListener("pagehide", () => camera.stop());
}

try {
    const response = await fetch("./assets/xiao-shou-la-da-shou.json");
    if (!response.ok) throw new Error("Score file unavailable");
    const score = await response.json();
    practice = new Practice(score);
    if (Number.isFinite(score.original_bpm)) {
        setText(byId("original-bpm"), `原曲 ${score.original_bpm} BPM`);
    }
    initializeControls();
    void document.fonts?.load('16px "FretCoach Huninn"').then(() => {
        currentDiagram = nextDiagram = undefined;
    }).catch(() => {});
    requestAnimationFrame(render);
} catch (error) {
    console.error(error);
    setText(feedback, "練習資料無法載入，請重新整理此網頁。");
    showToast("練習資料無法載入。");
}
