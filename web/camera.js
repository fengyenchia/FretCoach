import {NeckTracker} from "./neck-tracker.js";
import {drawCalibration, drawFretboard} from "./overlay.js";

const HAND_TIPS = {index: 8, middle: 12, ring: 16, pinky: 20};
const FINGER_NAMES = {index: "食指", middle: "中指", ring: "無名指", pinky: "小指"};
const CALIBRATION_POINTS = [
    "第 6 弦和琴枕的交點",
    "第 1 弦和琴枕的交點",
    "第 6 弦和第 5 格品絲的交點",
    "第 1 弦和第 5 格品絲的交點",
];
const GUITARS = {steel: {scaleMm: 645, spanNutMm: 36.5}, classical: {scaleMm: 650, spanNutMm: 43}};

function withTimeout(task, delay) {
    let timer;
    const timeout = new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error("載入逾時")), delay);
    });
    return Promise.race([task, timeout]).finally(() => clearTimeout(timer));
}

function loadOpenCv() {
    return withTimeout(new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = "./vendor/opencv.js";
        script.onerror = () => {
            script.remove();
            reject(new Error("無法載入琴頸追蹤"));
        };
        script.onload = () => {
            const cv = globalThis.cv;
            if (cv?.Mat) {
                resolve({cv});
            } else if (typeof cv?.then === "function") {
                // Older Emscripten builds pass a self-resolving thenable.
                cv.then((instance) => resolve({cv: instance ?? cv}), reject);
            } else if (cv) {
                cv.onRuntimeInitialized = () => resolve({cv});
            } else {
                reject(new Error("OpenCV 無法初始化"));
            }
        };
        document.head.append(script);
    }), 45000);
}

async function loadHandModel() {
    const {FilesetResolver, HandLandmarker} = await import("./vendor/mediapipe/vision_bundle.mjs");
    const files = await FilesetResolver.forVisionTasks("./vendor/mediapipe/wasm");
    const options = {
        baseOptions: {modelAssetPath: "./assets/hand_landmarker.task"},
        runningMode: "VIDEO",
        numHands: 2,
    };
    try {
        return await HandLandmarker.createFromOptions(files, {
            ...options, baseOptions: {...options.baseOptions, delegate: "GPU"},
        });
    } catch {
        return HandLandmarker.createFromOptions(files, options);
    }
}

async function loadFingerState() {
    const [response, {loadPyodide}] = await Promise.all([
        fetch(new URL("./assets/finger_judgment.py", import.meta.url)),
        import("./vendor/pyodide/pyodide.mjs"),
    ]);
    if (!response.ok) throw new Error("Finger judgment source unavailable");
    const indexURL = new URL("./vendor/pyodide/", import.meta.url).href;
    const runtime = await loadPyodide({indexURL});
    runtime.runPython(await response.text(), {filename: "finger_judgment.py"});
    return runtime.globals.get("FingerState");
}

function cameraError(error) {
    const messages = {
        NotAllowedError: "請在瀏覽器允許使用攝影機，再按一次開啟。",
        NotFoundError: "找不到攝影機，請確認已連接 webcam。",
        NotReadableError: "攝影機無法開啟，請確認其他程式是否正在使用。",
    };
    return messages[error.name] ?? "攝影機開啟失敗，請再試一次。";
}

export class CameraPractice {
    constructor(video, canvas) {
        this.video = video;
        this.canvas = canvas;
        this.ctx = canvas.getContext("2d", {willReadFrequently: true});
        this.cv = null;
        this.handModel = null;
        this.stream = null;
        this.loading = false;
        this.mirror = true;
        this.guitar = "steel";
        this.tracker = null;
        this.board = null;
        this.calibration = null;
        this.handPoints = [];
        this.fingerMatches = {};
        this.fingerStates = new Map();
        this.FingerState = null;
        this.lastChord = null;
        this.lastVideoTime = -1;
        this.lastHandAt = -Infinity;
        this.generation = 0;
        this.cameraNotice = "";
        this.handNotice = "";
        this.fingerNotice = "";
    }

    get calibrationText() {
        if (!this.calibration) {
            return "";
        }
        const index = this.calibration.points.length;
        return `${index + 1} / 4　請點${CALIBRATION_POINTS[index]}`;
    }

    get status() {
        if (this.cameraNotice) return this.cameraNotice;
        if (this.loading) return "正在開啟攝影機";
        if (!this.stream) return "攝影機未開啟";
        if (!this.cv) return "正在載入指板追蹤";
        if (this.calibration) return "畫面已定格";
        if (this.board) return "琴頸追蹤中";
        if (this.tracker) return "正在找回琴頸";
        return "請校正指板";
    }

    async start() {
        if (this.loading || this.stream) return;
        if (!navigator.mediaDevices?.getUserMedia) {
            this.cameraNotice = "請從 HTTPS 網址或 localhost 開啟，才能使用攝影機。";
            return;
        }
        this.cameraNotice = "";
        this.loading = true;
        const generation = ++this.generation;
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: {width: {ideal: 1280}, height: {ideal: 720}, facingMode: "user"},
                audio: false,
            });
            if (generation !== this.generation) {
                stream.getTracks().forEach((track) => track.stop());
                return;
            }
            this.stream = stream;
            this.video.srcObject = stream;
            for (const track of stream.getVideoTracks()) {
                track.addEventListener("ended", () => {
                    if (this.stream === stream) {
                        this.stop();
                        this.cameraNotice = "攝影機已中斷，請重新開啟。";
                    }
                }, {once: true});
            }
            await this.video.play();
            if (generation !== this.generation) return;
            this.syncFrameSize();
        } catch (error) {
            if (generation !== this.generation) return;
            this.stop();
            this.cameraNotice = cameraError(error);
            return;
        } finally {
            if (generation === this.generation) this.loading = false;
        }
        if (!this.cv && !this.cvLoading) {
            this.cvLoading = true;
            loadOpenCv().then(({cv}) => { this.cv = cv; }).catch(() => {
                this.cameraNotice = "琴頸追蹤載入失敗，請關閉攝影機後重試。";
            }).finally(() => { this.cvLoading = false; });
        }
        if (!this.handModel && !this.handLoading) {
            this.handLoading = true;
            this.handNotice = "正在載入手部辨識";
            loadHandModel().then((model) => {
                this.handModel = model;
                this.handNotice = "";
            }).catch(() => {
                this.handNotice = "手部辨識載入失敗。仍可看指位和刷弦提示。";
            }).finally(() => { this.handLoading = false; });
        }
        if (!this.FingerState && !this.fingerLoading) {
            this.fingerLoading = true;
            this.fingerNotice = "正在載入指位判定";
            loadFingerState().then((FingerState) => {
                this.FingerState = FingerState;
                this.fingerNotice = "";
            }).catch(() => {
                this.fingerNotice = "指位判定載入失敗，請關閉攝影機後重試。";
            }).finally(() => { this.fingerLoading = false; });
        }
    }

    stop() {
        this.generation++;
        this.stream?.getTracks().forEach((track) => track.stop());
        this.stream = null;
        this.loading = false;
        this.video.srcObject = null;
        this.calibration = null;
        this.resetTracking();
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    }

    resetTracking() {
        this.tracker?.dispose();
        this.tracker = null;
        this.board = null;
        this.handPoints = [];
        this.resetFingers();
        this.lastVideoTime = -1;
        this.lastHandAt = -Infinity;
    }

    syncFrameSize() {
        const width = Math.min(this.video.videoWidth, 720);
        const height = Math.round(width * this.video.videoHeight / this.video.videoWidth);
        if (width && height && (width !== this.canvas.width || height !== this.canvas.height)) {
            this.resetTracking();
            this.canvas.width = width;
            this.canvas.height = height;
        }
    }

    drawVideo() {
        const {width, height} = this.canvas;
        this.ctx.save();
        if (this.mirror) {
            this.ctx.translate(width, 0);
            this.ctx.scale(-1, 1);
        }
        this.ctx.drawImage(this.video, 0, 0, width, height);
        this.ctx.restore();
    }

    flip() {
        this.mirror = !this.mirror;
        this.calibration = null;
        const last = this.board?.corners;
        if (this.stream && this.video.readyState >= 2 && last) {
            this.resetTracking();
            this.drawVideo();
            this.setTracker(this.image(), last.map(({x, y}) => ({x: this.canvas.width - 1 - x, y})));
        } else {
            this.resetTracking();
        }
    }

    setGuitar(guitar) {
        if (this.guitar === guitar) return;
        this.guitar = guitar;
        this.calibration = null;
        const last = this.board?.corners;
        this.resetTracking();
        if (this.stream && this.video.readyState >= 2 && last) {
            this.drawVideo();
            this.setTracker(this.image(), last);
        }
    }

    image() {
        return this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height);
    }

    startCalibration() {
        if (!this.stream || !this.cv || this.video.readyState < 2) return false;
        this.drawVideo();
        this.resetFingers();
        this.calibration = {image: this.image(), points: []};
        this.cameraNotice = "";
        return true;
    }

    cancelCalibration() {
        this.calibration = null;
    }

    placeCalibration(event) {
        if (!this.calibration) return false;
        const bounds = this.canvas.getBoundingClientRect();
        const scale = Math.min(bounds.width / this.canvas.width, bounds.height / this.canvas.height);
        const x = (event.clientX - bounds.left - (bounds.width - this.canvas.width * scale) / 2) / scale;
        const y = (event.clientY - bounds.top - (bounds.height - this.canvas.height * scale) / 2) / scale;
        if (x < 0 || x >= this.canvas.width || y < 0 || y >= this.canvas.height) return false;
        const calibration = this.calibration;
        calibration.points.push({x, y});
        if (calibration.points.length !== 4) return false;
        this.calibration = null;
        return this.setTracker(calibration.image, calibration.points);
    }

    setTracker(image, corners) {
        try {
            const tracker = new NeckTracker(this.cv, image, corners, GUITARS[this.guitar]);
            this.resetTracking();
            this.tracker = tracker;
            this.board = tracker.referenceBoard;
            this.cameraNotice = "";
            return true;
        } catch (error) {
            this.cameraNotice = error.message || "校正失敗，請依序重點四個位置。";
            return false;
        }
    }

    currentHand(now) {
        if (!this.handModel || now - this.lastHandAt < 80) return false;
        this.lastHandAt = now;
        try {
            const result = this.handModel.detectForVideo(this.canvas, now);
            const hands = result.landmarks.map((points) => points.map(({x, y}) => ({
                x: x * this.canvas.width, y: y * this.canvas.height,
            })));
            if (this.board && hands.length > 1) {
                const center = this.board.point(3, 2, 0.5);
                const distance = (hand) => Math.min(...Object.values(HAND_TIPS).map((tip) =>
                    Math.hypot(hand[tip].x - center.x, hand[tip].y - center.y)));
                hands.sort((a, b) => distance(a) - distance(b));
            }
            this.handPoints = hands[0] ?? [];
            this.handNotice = "";
        } catch {
            this.handPoints = [];
            this.handNotice = "這個畫面暫時無法辨識手部。";
        }
        return true;
    }

    resetFingers() {
        for (const state of this.fingerStates.values()) state.destroy();
        this.fingerStates.clear();
        this.fingerMatches = {};
    }

    checkFingers(chord, now) {
        if (!this.handPoints.length) {
            this.resetFingers();
            return;
        }
        if (!this.FingerState) return;
        for (const [finger, [string, fret]] of Object.entries(chord.fingers)) {
            const tip = this.handPoints[HAND_TIPS[finger]];
            const point = this.board.worldPoint(tip.x, tip.y);
            let state = this.fingerStates.get(finger);
            if (!Number.isFinite(point.x) || !Number.isFinite(point.y)) {
                state?.reset();
                delete this.fingerMatches[finger];
                continue;
            }
            if (!state) {
                state = this.FingerState();
                this.fingerStates.set(finger, state);
            }
            const result = state.observe(point.x, point.y, string, fret, now / 1000,
                this.board.scaleMm, this.board.spanNutMm);
            try {
                const [u, v, , correct, showError] = result.toJs();
                this.fingerMatches[finger] = {u, v, correct, showError};
            } finally {
                result.destroy();
            }
        }
    }

    feedback(chord) {
        if (!this.board || this.calibration) return "";
        if (this.handNotice) return this.handNotice;
        if (this.fingerNotice) return this.fingerNotice;
        if (!this.handPoints.length) return "請讓按弦的手和手腕入鏡";
        for (const [finger, [string, fret]] of Object.entries(chord.fingers)) {
            const match = this.fingerMatches[finger];
            if (match?.showError) {
                return `${FINGER_NAMES[finger]}移到第 ${string} 弦、第 ${fret} 格`;
            }
        }
        const matches = Object.keys(chord.fingers).map((finger) => this.fingerMatches[finger]);
        if (matches.every((match) => match?.correct)) return "按弦位置正確，可以刷弦";
        return "請保持按弦位置";
    }

    render(now, chord, sweep) {
        if (this.calibration) {
            this.ctx.putImageData(this.calibration.image, 0, 0);
            drawCalibration(this.ctx, this.calibration.points);
            return;
        }
        if (!this.stream || this.video.readyState < 2) return;
        this.syncFrameSize();
        this.drawVideo();
        if (chord !== this.lastChord) {
            this.resetFingers();
            this.lastChord = chord;
        }
        let newHand = false;
        if (this.video.currentTime !== this.lastVideoTime) {
            this.lastVideoTime = this.video.currentTime;
            if (this.tracker) {
                newHand = this.currentHand(now);
                try {
                    this.board = this.tracker.update(this.image(), this.handPoints);
                } catch {
                    this.resetTracking();
                    this.cameraNotice = "追蹤已中斷，請重新校正指板。";
                }
            }
        }
        if (this.board) {
            if (newHand) this.checkFingers(chord, now);
            drawFretboard(this.ctx, this.board, chord, sweep, this.fingerMatches);
        } else if (this.fingerStates.size) {
            this.resetFingers();
        }
    }
}
