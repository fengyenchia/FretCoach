"""FretCoach webcam practice. See demo/README.md for controls."""
from __future__ import annotations

import argparse
import atexit
import json
import queue
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Thread

import cv2
import mediapipe as mp
import numpy as np

from button_cursor import ButtonCursor, button_at
from chord_audio import MicrophoneChordCheck
from chorus import DEFAULT_BPM, MAX_BPM, MIN_BPM, PRACTICE_PRESETS, TITLE, TRACKING_PAUSE_SECONDS, Practice
from finger_judgment import DEFAULT_DWELL, DEFAULT_WINDOW, WRONG_FRAMES_FOR_HINT, FingerState
from fretcoach import CHORDS, FINGERS, FINGER_NAMES, Fretboard, contact_point, draw_number, fret_distance
from fretboard_tracking import CORNER_NAMES, FretboardTracker, contour
from practice_view import (
    ACCENT_BGR, CHORD_SHORTCUTS, FINGER_NUMBER, NEXT_FINGER_MARK_BGR,
    SCOPE_LABELS, draw_strum_strings, practice_report_image, render,
)

HERE = Path(__file__).parent
MODEL = HERE / "models" / "hand_landmarker.task"
CHORD_KEYS = dict(CHORD_SHORTCUTS)
RED, GREY, WHITE = (60, 60, 230), (170, 170, 170), (255, 255, 255)
RAW_TIP_BLUE = (255, 180, 111)
FINGER_MARK_OPACITY = 0.50
TARGET_RADIUS = 24
WINDOW = "FretCoach"
EXIT_KEY = "\x1b"
BPM_STEP = 5
CAMERA_LOCAL_CONTRAST_BLEND = 0.65
CAMERA_EDGE_STRENGTH = 0.40
CAMERA_EDGE_THRESHOLD = 3
# Positive values move microphone audio later relative to the video.
AUDIO_SYNC_DELAY_SECONDS = 14.00


class ScreenRecorder:
    """Record the composed Demo and microphone, then mux them into an MP4."""

    def __init__(self, fps=20):
        self.fps = fps
        self.writer = None
        self.path = None
        self.video_path = None
        self.audio_path = None
        self.audio_file = None
        self.audio_rate = None
        self.audio_samples = 0
        self.audio_started = False
        self.audio_blocks = queue.SimpleQueue()
        self.next_frame_at = None
        self.started_at = None
        self.frames_written = 0
        self.size = None
        self.failed = False
        self.closed = False
        self.keep = False

    def mark_complete(self):
        """Keep this session's recording after a complete song report is saved."""
        self.keep = True

    def record_audio(self, block, end, rate):
        # Called by the existing microphone callback. Disk writes stay on the video thread.
        if not self.closed:
            self.audio_blocks.put((block, end, rate))

    def _silence(self, count):
        while count > 0:
            chunk = min(count, 65536)
            self.audio_file.writeframesraw(bytes(chunk * 2))
            self.audio_samples += chunk
            count -= chunk

    def _drain_audio(self):
        while True:
            try:
                block, end, rate = self.audio_blocks.get_nowait()
            except queue.Empty:
                break
            if self.audio_file is None:
                self.audio_rate = rate
                # Keep the intermediate WAV outside the project's output folder.
                temp_dir = Path(tempfile.gettempdir())
                self.audio_path = temp_dir / f"{self.path.stem}.wav"
                self.audio_file = wave.open(str(self.audio_path), "wb")
                self.audio_file.setnchannels(1)
                self.audio_file.setsampwidth(2)
                self.audio_file.setframerate(rate)
            if rate != self.audio_rate:
                continue  # The default input device is expected to retain its sample rate.
            # Append callback blocks in their original order. Re-aligning each
            # block to the UI clock can create gaps and a metallic/robotic sound
            # when the camera loop runs at a different cadence.
            if not self.audio_started:
                # The microphone may start after the first video frame. Keep
                # that real delay as leading silence so audio does not play early.
                start = end - len(block) / rate
                target = self.started_at + AUDIO_SYNC_DELAY_SECONDS
                if end <= target:
                    # The microphone may have collected audio while the first
                    # camera frame was still being prepared. Discard it.
                    continue
                if start < target:
                    block = block[min(len(block), round((target - start) * rate)):]
                else:
                    self._silence(round((start - target) * rate))
                self.audio_started = True
            if len(block):
                pcm = np.asarray(np.clip(block, -1, 1) * 32767, dtype="<i2")
                self.audio_file.writeframesraw(pcm.tobytes())
                self.audio_samples += len(block)

    def write(self, frame):
        if self.failed or self.closed:
            return
        now = time.perf_counter()
        height, width = frame.shape[:2]
        if self.writer is None:
            folder = HERE / "output" / "videos"
            folder.mkdir(parents=True, exist_ok=True)
            session_id = f"{datetime.now():%Y%m%d_%H%M%S_%f}"
            stem = f"fretcoach_{session_id}"
            self.session_id = session_id
            self.path = folder / (stem + ".mp4")
            for suffix, codec in ((".video.mp4", "mp4v"), (".video.avi", "MJPG")):
                path = folder / (stem + suffix)
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), self.fps, (width, height))
                if writer.isOpened():
                    self.writer, self.video_path = writer, path
                    self.size = (width, height)
                    self.next_frame_at = now
                    self.started_at = now
                    print(f"畫面與麥克風錄影中：{self.path}")
                    break
                writer.release()
            if self.writer is None:
                self.failed = True
                print("無法建立錄影檔；練習畫面仍可正常使用。")
                return
        if (width, height) != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        # Duplicate the most recent screen if rendering runs below the video FPS.
        # Cap a long stall so one frozen camera read cannot fill the recording.
        count = min(60, max(0, int((now - self.next_frame_at) * self.fps) + 1))
        for _ in range(count):
            self.writer.write(frame)
        self.frames_written += count
        if count:
            self.next_frame_at = now + 1 / self.fps if count == 60 else self.next_frame_at + count / self.fps
        self._drain_audio()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.writer is None:
            return
        self.writer.release()
        self.writer = None
        self._drain_audio()
        if not self.keep:
            for path in (self.video_path, self.audio_path):
                if path is not None and path.is_file():
                    path.unlink()
            print("練習未完成，已刪除暫存錄影。")
            return
        if self.audio_file is None:
            if self.video_path.suffix == ".mp4":
                self.video_path.replace(self.path)
                saved = self.path
            else:
                saved = self.video_path  # Preserve the AVI container if MP4 encoding was unavailable.
            print(f"沒有麥克風收音，影片未包含音軌：{saved}")
            return
        self._silence(max(0, round(self.frames_written * self.audio_rate / self.fps) - self.audio_samples))
        self.audio_file.close()
        self.audio_file = None
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            if self.audio_path.is_file():
                self.audio_path.unlink()
            print(f"找不到 FFmpeg；只保留無聲影片：{self.video_path}")
            return
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-i", str(self.video_path),
                   "-i", str(self.audio_path), "-map", "0:v:0", "-map", "1:a:0",
                   "-c:v", "copy" if self.video_path.suffix == ".mp4" else "libx264",
                   "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(self.path)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0 or not self.path.is_file() or self.path.stat().st_size == 0:
            if self.audio_path.is_file():
                self.audio_path.unlink()
            print(f"影音合併失敗；只保留無聲影片：{self.video_path}；{result.stderr.strip()}")
            return
        self.video_path.unlink()
        self.audio_path.unlink()
        print(f"影音錄影已儲存：{self.path}")


def save_practice_report(practice, session_id=None):
    output_dir = HERE / "output/images"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now()
    session_id = session_id or f"{timestamp:%Y%m%d_%H%M%S_%f}"
    filename = f"fretcoach_{session_id}.png"
    report = practice_report_image(
        TITLE, SCOPE_LABELS[practice.scope], timestamp,
        practice.report_bpm or practice.bpm,
        practice.report, practice.sound_report, practice.report_details,
    )
    path = output_dir / filename
    if not cv2.imwrite(str(path), report):
        raise OSError(f"無法儲存練習報告：{path}")
    return path


def enhance_camera_frame(frame, clahe):
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    luminance = ycrcb[:, :, 0]
    # Blend with the original luminance to limit the amplification of camera noise.
    contrast = cv2.addWeighted(
        luminance, 1 - CAMERA_LOCAL_CONTRAST_BLEND,
        clahe.apply(luminance), CAMERA_LOCAL_CONTRAST_BLEND, 0,
    )
    smooth = cv2.GaussianBlur(contrast, (5, 5), 0.85)
    edges = cv2.compare(cv2.absdiff(contrast, smooth), CAMERA_EDGE_THRESHOLD, cv2.CMP_GE)
    sharpened = cv2.addWeighted(contrast, 1 + CAMERA_EDGE_STRENGTH, smooth, -CAMERA_EDGE_STRENGTH, 0)
    # Leave very small luminance variations alone so the fine detail pass does not sharpen mild noise.
    cv2.copyTo(sharpened, edges, contrast)
    ycrcb[:, :, 0] = contrast
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def play_click(accent):
    try:
        import winsound
    except ImportError:  # macOS: winsound is Windows-only, use the system sounds instead.
        sound = "/System/Library/Sounds/Tink.aiff" if accent else "/System/Library/Sounds/Pop.aiff"
        subprocess.run(["afplay", sound], check=False)
        return

    try:
        winsound.Beep(1240 if accent else 840, 38)
    except RuntimeError:
        pass  # The visual beat remains available if Windows audio is unavailable.


def make_hand_landmarker(running_mode):
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=running_mode,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(opts)


def hand_pixels(result, size):
    if not result.hand_landmarks:
        return None
    return np.float32([(point.x * size[0], point.y * size[1]) for point in result.hand_landmarks[0]])


def hand_search_rect(frame_shape, corners):
    height, width = frame_shape[:2]
    span = np.linalg.norm(corners[2:].mean(axis=0) - corners[:2].mean(axis=0))
    # Leave space around the neck for the palm and wrist on either side.
    pad = np.maximum((span * 0.27, span * 0.72), (24, 65))
    left, top = np.maximum(0, np.floor(corners.min(axis=0) - pad)).astype(int)
    right, bottom = np.minimum((width, height), np.ceil(corners.max(axis=0) + pad)).astype(int)
    if min(right - left, bottom - top) < 48 or (right - left) * (bottom - top) > 0.88 * width * height:
        return None
    return left, top, right, bottom


def find_hand_near_board(landmarker, rgb, corners, rect):
    left, top, right, bottom = rect
    crop = np.ascontiguousarray(rgb[top:bottom, left:right])
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
    hand = hand_pixels(result, (right - left, bottom - top))
    if hand is None:
        return None
    hand += (left, top)
    # A hand elsewhere in the crop is not necessarily the fretting hand.
    board = contour(corners)
    margin = max(12, 0.12 * float(np.ptp(corners, axis=0).max()))
    if any(cv2.pointPolygonTest(board, tuple(hand[tip]), True) >= -margin for tip, _ in FINGERS.values()):
        return hand
    return None


def window_open():
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def read_key(delay):
    return chr(cv2.waitKey(delay) & 0xFF).lower()


_MAC_SCREEN_SIZE = "unset"
MAC_TITLE_BAR = 28


def mac_screen_size():
    """macOS: OpenCV's fullscreen is unreliable on macOS, so size the window to the usable screen area."""
    global _MAC_SCREEN_SIZE
    if _MAC_SCREEN_SIZE == "unset":
        _MAC_SCREEN_SIZE = None
        if sys.platform == "darwin":
            script = ('ObjC.import("AppKit"); var v = $.NSScreen.mainScreen.visibleFrame;'
                      '[v.size.width, v.size.height].join(",")')
            try:
                out = subprocess.run(["osascript", "-l", "JavaScript", "-e", script],
                                     capture_output=True, text=True, timeout=5).stdout
                w, h = (int(float(v)) for v in out.split(","))
                _MAC_SCREEN_SIZE = (w, h - MAC_TITLE_BAR)
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    return _MAC_SCREEN_SIZE


def window_size():
    screen = mac_screen_size()
    if screen is not None:
        return screen
    _, _, w, h = cv2.getWindowImageRect(WINDOW)
    return w, h


def show_frame(frame, chord, practice, feedback, calibrating=False, *,
               show_points=False, menu_open=False, selected_preset=None, cursor=None, sound_feedback=None,
               metronome_enabled=True, recorder=None):
    w, h = window_size()
    image, camera_rect, controls = render(
        frame, chord, practice, feedback, (w, h), calibrating=calibrating,
        show_points=show_points, menu_open=menu_open, selected_preset=selected_preset, sound_feedback=sound_feedback,
        metronome_enabled=metronome_enabled,
    )
    if menu_open:
        controls = {name: rect for name, rect in controls.items() if name == "mode_menu" or name in PRACTICE_PRESETS}
    elif practice is not None:
        if practice.bpm <= MIN_BPM:
            controls.pop("tempo_down", None)
        if practice.bpm >= MAX_BPM:
            controls.pop("tempo_up", None)
    cv2.imshow(WINDOW, image)
    if recorder is not None:
        recorder.write(image)
    if cursor is not None:
        cursor.update(controls)
    return camera_rect, controls


def calibrate(frame, chord, practice, cursor=None, recorder=None) -> dict | None:
    pts = []
    names = ("第 6 弦和琴枕的交點", "第 1 弦和琴枕的交點",
             "第 6 弦和第 5 格品絲的交點", "第 1 弦和第 5 格品絲的交點")
    camera_rect = None
    h, w = frame.shape[:2]
    hover = None

    def on_mouse(ev, x, y, *_):
        nonlocal hover
        if ev not in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN) or camera_rect is None:
            return
        left, top, shown_w, shown_h = camera_rect
        if not (left <= x < left + shown_w and top <= y < top + shown_h):
            hover = None
            return
        # Match OpenCV's pixel-center mapping when the camera preview is enlarged.
        hover = (min(w - 1, max(0.0, (x - left + 0.5) * w / shown_w - 0.5)),
                 min(h - 1, max(0.0, (y - top + 0.5) * h / shown_h - 0.5)))
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < len(names):
            pts.append(hover)

    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while len(pts) < len(names) and window_open():
            image = frame.copy()
            for i, (px, py) in enumerate(pts, start=1):
                x, y = round(px), round(py)
                cv2.circle(image, (x, y), 5, ACCENT_BGR, 2, cv2.LINE_AA)
                draw_number(image, i, (x + 18, y - 14), 0.8, ACCENT_BGR, bold=False)
            if hover is not None:
                draw_calibration_zoom(image, frame, hover)
            hint = f"校正 {len(pts) + 1}/4　請點{names[len(pts)]}"
            camera_rect, _ = show_frame(image, chord, practice, hint, calibrating=True,
                                        cursor=cursor, recorder=recorder)
            key = read_key(20)
            if key == "c":
                return None
            if key == EXIT_KEY:
                cv2.destroyWindow(WINDOW)
                return None
    finally:
        if window_open():
            cv2.setMouseCallback(WINDOW, lambda *_: None)
    if len(pts) != len(names):
        return None
    return dict(zip(CORNER_NAMES, pts))


def draw_calibration_zoom(image, source, point):
    """Show the original pixels around the cursor beside the calibration point."""
    height, width = source.shape[:2]
    size = min(130, width, height)
    x, y = map(round, point)
    left = max(0, min(width - size, x + 18 if x + 18 + size <= width else x - size - 18))
    top = max(0, min(height - size, y - size // 2))
    patch = cv2.getRectSubPix(source, (23, 23), point)
    zoom = cv2.resize(patch, (size, size), interpolation=cv2.INTER_NEAREST)
    cx, cy = size // 2, size // 2
    cv2.rectangle(zoom, (0, 0), (size - 1, size - 1), (26, 26, 26), 2)
    cv2.circle(zoom, (cx, cy), 4, (26, 26, 26), 3, cv2.LINE_AA)
    cv2.circle(zoom, (cx, cy), 4, ACCENT_BGR, 1, cv2.LINE_AA)
    image[top:top + size, left:left + size] = zoom


def mirror_corners(corners, width):
    return {name: (width - 1 - x, y) for name, (x, y) in corners.items()}


def draw_contact_pair(image, tip, contact, number):
    raw = tuple(round(float(x)) for x in tip)
    corrected = tuple(round(float(x)) for x in contact)
    black = (0, 0, 0)
    cv2.line(image, raw, corrected, WHITE, 1, cv2.LINE_AA)
    cv2.circle(image, raw, 12, black, 5, cv2.LINE_AA)
    cv2.circle(image, raw, 12, RAW_TIP_BLUE, 2, cv2.LINE_AA)
    cv2.circle(image, corrected, 8, black, -1, cv2.LINE_AA)
    cv2.circle(image, corrected, 5, ACCENT_BGR, -1, cv2.LINE_AA)
    draw_number(image, number, (raw[0] + 24, raw[1] - 18), 0.8, WHITE)


def target_world(board: Fretboard, string: int, fret: int, *, cell_position=0.7):
    """Where the finger should land: just behind the fret wire (70% of the way into the cell)."""
    lo, hi = fret_distance(fret - 1, board.scale_mm), fret_distance(fret, board.scale_mm)
    u = float(lo + cell_position * (hi - lo))
    return np.array([u, board.string_v(string, u)], dtype=np.float32)


def draw_finger_target(markers, point, finger, color):
    cv2.circle(markers, point, TARGET_RADIUS, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(markers, point, TARGET_RADIUS, color, 3, cv2.LINE_AA)
    draw_number(markers, FINGER_NUMBER[finger], point, 1.3, color, bold=False, outline=False)


def draw_fingering_preview(markers, board, current_chord, next_chord):
    current_positions = {position: finger for finger, position in CHORDS[current_chord].items()}
    for finger, (string, fret) in CHORDS[next_chord].items():
        current_finger = current_positions.get((string, fret))
        if current_finger == finger:
            continue
        cell_position = 0.28 if current_finger is not None else 0.7
        point = board.to_image([target_world(board, string, fret, cell_position=cell_position)])[0]
        draw_finger_target(markers, tuple(map(int, point)), finger, NEXT_FINGER_MARK_BGR)


def active_preset(practice, chord):
    if practice is None:
        return "single_d" if chord == PRACTICE_PRESETS["single_d"].chord else None
    for name, preset in PRACTICE_PRESETS.items():
        if (preset.mode, preset.strum) == (practice.mode, practice.strum):
            return name
    return None


def list_mac_cameras():
    """Camera names in AVFoundation order (may not match OpenCV's indexes)."""
    if sys.platform != "darwin" or shutil.which("ffmpeg") is None:
        return []
    out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                         capture_output=True, text=True, timeout=10).stderr
    names, in_video = [], False
    for line in out.splitlines():
        if "video devices" in line:
            in_video = True
        elif "audio devices" in line:
            break
        elif in_video and "] [" in line:
            name = line.split("] [", 1)[1].split("] ", 1)[1]
            if not name.startswith("Capture screen"):
                names.append(name)
    return names


def resolve_camera(choice):
    """--camera: an index, a name fragment, or 'auto' (prefer an iPhone via Continuity Camera)."""
    if choice.isdigit():
        return int(choice)
    names = list_mac_cameras()
    if choice == "auto":
        # Continuity Camera is listed under the phone's own name, so prefer any non-built-in, non-desk-view camera.
        def is_phone(name):
            lower = name.lower()
            return "iphone" in lower or not any(k in lower for k in ("macbook", "facetime", "桌上視角", "desk view"))
        matches = [i for i, name in enumerate(names) if is_phone(name)]
    else:
        matches = [i for i, name in enumerate(names) if choice.lower() in name.lower()]
    if matches:
        index = matches[0]
        print(f"使用相機 [{index}] {names[index]}")
        return index
    if choice != "auto":
        raise SystemExit(f"找不到名稱包含「{choice}」的相機。目前可用：{names}")
    print(f"沒有偵測到 iPhone，改用相機 [0] {names[0] if names else ''}")
    return 0


def run(a, geometry_worker):
    if not MODEL.is_file():
        raise SystemExit(f"Missing hand tracking model: {MODEL}. Download it using demo/README.md.")
    cap = cv2.VideoCapture(resolve_camera(a.camera))
    camera_error = "Cannot read the default camera."
    if not cap.isOpened():
        cap.release()
        raise SystemExit(camera_error)
    lm = make_hand_landmarker(mp.tasks.vision.RunningMode.VIDEO)
    crop_landmarker = None
    missed_hand_frames = 0
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    song_practice = Practice(a.mode, a.bpm, a.strum)
    practice = None if a.chord else song_practice
    chord = a.chord or practice.step.chord
    mirror = True
    show_points = a.show_points
    states = {f: FingerState(a.window, a.dwell) for f in FINGERS}
    menu_open = False
    tracker = None
    microphone = None
    calibration_hint = "按 C 校正琴頸，再開始練習"
    lost_since = None
    paused_for_tracking = False
    metronome_enabled = not a.mute
    t0, lat, hits = time.perf_counter(), [], {"frames": 0, "board": 0, "hand": 0, "all_ok": 0}
    if mac_screen_size() is not None:
        # macOS: the window takes the rendered image's exact size, so nothing is letterboxed.
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(WINDOW, 0, 0)
    else:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1040, 704)
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cursor = ButtonCursor(WINDOW) if cv2.currentUIFramework() == "WIN32" else None
    controls = {}
    rendered_at = t0
    recorder = ScreenRecorder()
    atexit.register(recorder.close)

    def apply_preset(preset):
        nonlocal practice, chord, paused_for_tracking
        paused_for_tracking = False
        song_practice.reset_tracking_observation()
        if microphone is not None:
            microphone.reset_for_chord(chord)
        if preset.chord is not None:
            practice, chord = None, preset.chord
        else:
            practice = song_practice
            practice.mode, practice.strum, practice.bpm = preset.mode, preset.strum, preset.bpm
            if practice.complete:
                practice.reset()
            else:
                practice.move(0)
            chord = practice.step.chord
        for state in states.values():
            state.reset()

    def on_practice_mouse(event, x, y, *_):
        nonlocal menu_open, paused_for_tracking, metronome_enabled
        if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONDBLCLK):
            return
        hit = button_at(controls, x, y)
        if menu_open:
            if event == cv2.EVENT_LBUTTONDOWN:
                menu_open = False
                if hit in PRACTICE_PRESETS:
                    apply_preset(PRACTICE_PRESETS[hit])
            return
        if hit == "mode_menu" and event == cv2.EVENT_LBUTTONDOWN:
            menu_open = True
        elif practice is not None:
            if hit == "toggle_metronome":
                if event == cv2.EVENT_LBUTTONDOWN:
                    metronome_enabled = not metronome_enabled
            elif hit in SCOPE_LABELS:
                if SCOPE_LABELS[hit] != practice.scope:
                    paused_for_tracking = False
                practice.set_scope(hit)
            elif hit in ("tempo_down", "tempo_up"):
                practice.change_bpm(BPM_STEP if hit == "tempo_up" else -BPM_STEP, rendered_at)

    cv2.setMouseCallback(WINDOW, on_practice_mouse)

    while True:
        ok, camera_frame = cap.read()
        if not ok:
            break
        if microphone is None:
            microphone = MicrophoneChordCheck(audio_sink=recorder.record_audio)
        now = time.perf_counter()
        ts_ms = int((now - t0) * 1000)
        h, w = camera_frame.shape[:2]
        tic = time.perf_counter()
        rgb = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
        hand = hand_pixels(res, (w, h))
        if hand is None:
            missed_hand_frames += 1
            if (tracker is not None and tracker.lost_frames <= 8
                    and (missed_hand_frames == 1 or missed_hand_frames % 3 == 0)):
                rect = hand_search_rect(rgb.shape, tracker.last_corners)
                if rect is not None:
                    if crop_landmarker is None:
                        crop_landmarker = make_hand_landmarker(mp.tasks.vision.RunningMode.IMAGE)
                    hand = find_hand_near_board(crop_landmarker, rgb, tracker.last_corners, rect)
        if hand is not None:
            missed_hand_frames = 0

        enhanced_frame = enhance_camera_frame(camera_frame, clahe)
        board = tracker.update(enhanced_frame, hand) if tracker is not None else None

        if board is not None:
            hits["board"] += 1
            lost_since = None
        elif lost_since is None:
            lost_since = now
        if practice is not None:
            if board is not None and paused_for_tracking:
                practice.toggle_play(now)
                paused_for_tracking = False
            elif (lost_since is not None and now - lost_since >= TRACKING_PAUSE_SECONDS
                  and practice.running_since is not None):
                practice.toggle_play(now)
                paused_for_tracking = not practice.complete
            # Wait for calibration before starting the manual rhythm and its metronome.
            click = practice.tick(now) if tracker is not None else None
            if click is not None and metronome_enabled:
                Thread(target=play_click, args=(click,), daemon=True).start()
            if chord != practice.step.chord:
                chord = practice.step.chord
                for state in states.values():
                    state.reset()
        # Every practice mode displays the same enhanced camera frame used by fretboard tracking.
        frame = cv2.flip(enhanced_frame, 1) if mirror else enhanced_frame.copy()
        view_hand = hand
        if mirror:
            if board is not None:
                board = Fretboard(mirror_corners(board.corners, w))
            if hand is not None:
                view_hand = hand.copy()
                view_hand[:, 0] = w - 1 - view_hand[:, 0]
        hits["frames"] += 1
        targets = {}
        markers = None
        contacts = {}
        if view_hand is not None and (board is not None or show_points):
            contacts = {finger: contact_point(view_hand, finger, a.k) for finger in CHORDS[chord]}
        if board is not None:
            board.draw(frame, color=ACCENT_BGR)  # grid first, finger markers on top
        if board is not None and not show_points:
            sweep = practice.strum_sweep if practice is not None else None
            draw_strum_strings(frame, board, chord, sweep=sweep)
        if show_points:
            if contacts:
                markers = frame.copy()
                for finger, contact in contacts.items():
                    tip_index, _ = FINGERS[finger]
                    draw_contact_pair(markers, view_hand[tip_index], contact, FINGER_NUMBER[finger])
        elif board is not None:
            markers = frame.copy()
            next_step = practice.fingering_preview if practice is not None else None
            if next_step is not None:
                draw_fingering_preview(markers, board, chord, next_step.chord)
            for finger, (string, fret) in CHORDS[chord].items():
                point = board.to_image([target_world(board, string, fret)])[0]
                targets[finger] = tuple(map(int, point))
                draw_finger_target(markers, targets[finger], finger, WHITE)
        if board is None:
            if tracker is None:
                msg = calibration_hint
            elif tracker.out_of_view:
                msg = "前 3 格有一部分出框，請把琴頸移回畫面"
            elif tracker.recovery_checks:
                msg = "正在確認琴弦和品絲…"
            elif tracker.geometry_work is not None:
                msg = "正在從全畫面找琴頸…"
            elif tracker.lost_frames <= 5:
                msg = "正在找回琴頸…"
            else:
                msg = "請讓琴頸入鏡並停穩，正在嘗試找回"
        elif hand is None:
            msg = "未辨識到按弦手，請讓手掌和手腕入鏡"
        if board is None or hand is None:
            for s in states.values():
                s.reset()
        else:
            hits["hand"] += 1
            all_ok, feedback_ok, first_err = True, True, None
            follow_bpm = practice.bpm if practice is not None and practice.mode == "slow" else None
            for finger, (want_s, want_f) in CHORDS[chord].items():
                st = states[finger]
                u, v = board.to_world([contacts[finger]])[0]
                smooth_u, smooth_v, detected_correct, correct, show_error = st.observe(
                    float(u), float(v), want_s, want_f, now,
                    board.scale_mm, board.span_nut_mm, board.span_per_fret_mm,
                    bpm=follow_bpm,
                )
                all_ok &= detected_correct
                feedback_ok &= correct
                if markers is not None and not show_points:
                    p = tuple(map(int, board.to_image([(smooth_u, smooth_v)])[0]))
                    if correct:
                        cv2.circle(markers, targets[finger], TARGET_RADIUS, ACCENT_BGR, 6, cv2.LINE_AA)
                        cv2.circle(markers, p, 9, ACCENT_BGR, -1, cv2.LINE_AA)
                    elif show_error:
                        cv2.drawMarker(markers, p, RED, cv2.MARKER_TILTED_CROSS, 36, 6, cv2.LINE_AA)
                        cv2.arrowedLine(markers, p, targets[finger], RED, 3, cv2.LINE_AA, tipLength=0.22)
                    else:
                        cv2.circle(markers, p, 12, GREY, -1, cv2.LINE_AA)
                if show_error and first_err is None:
                    first_err = f"{FINGER_NAMES[finger]}移到第 {want_s} 弦、第 {want_f} 格"
            hits["all_ok"] += all_ok
            if practice is not None and practice.playing:
                if all_ok and all(states[f].confirmed_correct for f in contacts):
                    practice.fingering_results[practice.index] = True
                elif first_err is not None:
                    practice.fingering_results[practice.index] = False
            msg = "按弦位置正確，可以刷弦" if feedback_ok else (first_err or "保持指位，辨識中…")
        if markers is not None:
            cv2.addWeighted(frame, 1 - FINGER_MARK_OPACITY, markers, FINGER_MARK_OPACITY, 0, dst=frame)
        lat.append((time.perf_counter() - tic) * 1000)

        if practice is None:
            sound_feedback = microphone.poll(chord)
        else:
            targets = practice.schedule_strums(now)
            sound_feedback = microphone.poll_scheduled(targets)
            for target, result, reason in microphone.scheduled_results:
                practice.record_sound_result(result, reason, index=target["index"])
        if (practice is not None and practice.complete and not microphone.scheduled_pending
                and practice.report_saved_path is None):
            try:
                practice.report_saved_path = str(save_practice_report(practice, recorder.session_id))
                recorder.mark_complete()
                print(f"練習結果已儲存：{practice.report_saved_path}")
            except OSError as exc:
                practice.report_saved_path = ""
                print(f"練習結果儲存失敗：{exc}")

        _, controls = show_frame(
            frame, chord, practice, msg, show_points=show_points,
            menu_open=menu_open, cursor=cursor,
            selected_preset=active_preset(practice, chord),
            sound_feedback=sound_feedback,
            metronome_enabled=metronome_enabled,
            recorder=recorder,
        )
        if practice is not None and (practice.playing or paused_for_tracking):
            practice.record_tracking(board is not None, now)
        rendered_at = now
        key = read_key(1)
        if key == EXIT_KEY or not window_open():
            break
        if key == "m":
            mirror = not mirror
        if key == "c":
            menu_open = False
            paused_for_tracking = False
            if microphone is not None:
                microphone.close()
                microphone = None
            if practice is not None:
                practice.reset_tracking_observation()
            for state in states.values():
                state.reset()
            if practice is not None and practice.running_since is not None:
                practice.toggle_play(time.perf_counter())
            calibration_frame = cv2.flip(enhanced_frame, 1) if mirror else enhanced_frame
            c = calibrate(calibration_frame, chord, practice, cursor, recorder)
            if not window_open():
                break
            cv2.setMouseCallback(WINDOW, on_practice_mouse)
            if practice is not None and practice.mode == "manual" and not practice.complete:
                practice.move(0)
            if c:
                corners = mirror_corners(c, w) if mirror else c
                if tracker is not None:
                    tracker.reset_geometry_search()
                try:
                    tracker = FretboardTracker(enhanced_frame, corners, hand, geometry_worker)
                    missed_hand_frames = 0
                except ValueError as exc:
                    tracker = None
                    calibration_hint = f"校正未成功：{exc}"
        if practice is not None and key == " ":
            if practice.complete:
                practice.reset()
                chord = practice.step.chord
                paused_for_tracking = False
                lost_since = None
                for state in states.values():
                    state.reset()
                if microphone is not None:
                    microphone.reset_for_chord(chord)
                if practice.mode == "slow" and board is None:
                    paused_for_tracking = True
                elif practice.mode == "slow":
                    practice.toggle_play(time.perf_counter())
            elif practice.mode == "manual":
                practice.move(1)
            elif paused_for_tracking:
                # Space during a tracking pause leaves playback paused after recovery.
                paused_for_tracking = False
                practice.reset_tracking_observation()
            elif board is not None or practice.running_since is not None:
                if practice.running_since is not None:
                    practice.reset_tracking_observation()
                practice.toggle_play(time.perf_counter())
        elif practice is None and key in CHORD_KEYS:
            chord = CHORD_KEYS[key]
            for s in states.values():
                s.reset()

    if tracker is not None:
        tracker.reset_geometry_search()
    if microphone is not None:
        microphone.close()
    cap.release()
    lm.close()
    if crop_landmarker is not None:
        crop_landmarker.close()
    if cursor is not None:
        cursor.close()
    cv2.destroyAllWindows()
    recorder.close()
    if not hits["frames"]:
        raise SystemExit(camera_error)
    lat = np.array(lat[5:] or lat)  # skip warm-up frames
    stats = {"frames": hits["frames"], "board_tracked": hits["board"],
             "hand_detected": hits["hand"], "chord_all_correct": hits["all_ok"],
             "latency_ms_mean": round(float(lat.mean()), 1), "latency_ms_p95": round(float(np.percentile(lat, 95)), 1)}
    print(json.dumps(stats))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chord", choices=list(CHORDS), help="open the single-chord test instead of the chorus")
    ap.add_argument("--mode", choices=["manual", "slow"], default="slow")
    ap.add_argument("--strum", choices=["beginner", "standard"], default="beginner",
                    help="chorus strum pattern: one downstroke per beat (default) or down/up pattern")
    ap.add_argument("--bpm", type=int, default=DEFAULT_BPM,
                    help=f"initial practice tempo, {MIN_BPM}-{MAX_BPM} (default: {DEFAULT_BPM})")
    ap.add_argument("--camera", default="0",
                    help="camera index (default 0), a name fragment, or 'auto' to prefer an iPhone; "
                         "on macOS, name matching may pick the wrong index, so pass the index if it does")
    ap.add_argument("--mute", action="store_true", help="keep the visual beat and mute the metronome")
    ap.add_argument("--k", type=float, default=0.0, help="contact-point correction (default: 0, off)")
    ap.add_argument("--show-points", action="store_true", help="compare raw fingertips and corrected contact points")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="maximum frames to average")
    ap.add_argument("--dwell", type=float, default=DEFAULT_DWELL,
                    help=f"base stillness time with {WRONG_FRAMES_FOR_HINT} consecutive wrong frames; scaled with tempo in auto practice")
    args = ap.parse_args()
    if not MIN_BPM <= args.bpm <= MAX_BPM:
        ap.error(f"--bpm must be between {MIN_BPM} and {MAX_BPM}")
    if args.window < 1:
        ap.error("--window must be a positive integer")
    with ThreadPoolExecutor(max_workers=1) as geometry_worker:
        run(args, geometry_worker)
