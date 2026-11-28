"""FretCoach webcam practice. See demo/README.md for controls."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Thread

import cv2
import mediapipe as mp
import numpy as np

from button_cursor import ButtonCursor, button_at
from chorus import DEFAULT_BPM, MAX_BPM, MIN_BPM, PRACTICE_PRESETS, Practice
from finger_judgment import DEFAULT_DWELL, DEFAULT_WINDOW, WRONG_FRAMES_FOR_HINT, FingerState
from fretcoach import CHORDS, FINGERS, FINGER_NAMES, Fretboard, contact_point, draw_number, fret_distance
from fretboard_tracking import CORNER_NAMES, FretboardTracker
from practice_view import ACCENT_BGR, CHORD_SHORTCUTS, FINGER_NUMBER, SCOPE_LABELS, draw_strum_strings, render

HERE = Path(__file__).parent
MODEL = HERE / "models" / "hand_landmarker.task"
CHORD_KEYS = dict(CHORD_SHORTCUTS)
GUITARS = {"steel": dict(scale_mm=645.0, span_nut_mm=36.5), "classical": dict(scale_mm=650.0, span_nut_mm=43.0)}
RED, GREY, WHITE = (60, 60, 230), (170, 170, 170), (255, 255, 255)
RAW_TIP_BLUE = (255, 180, 111)
FINGER_MARK_OPACITY = 0.50
TARGET_RADIUS = 8
WINDOW = "FretCoach"
EXIT_KEY = "\x1b"
BPM_STEP = 5


def play_click(accent):
    import winsound

    try:
        winsound.Beep(1240 if accent else 840, 38)
    except RuntimeError:
        pass  # The visual beat remains available if Windows audio is unavailable.


def make_video_landmarker():
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(opts)


def window_open():
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def read_key(delay):
    return chr(cv2.waitKey(delay) & 0xFF).lower()


def show_frame(frame, chord, practice, feedback, fullscreen, calibrating=False, *,
               focus_bounds=None, camera_rows=None, full_camera_view=False, show_points=False,
               menu_open=False, selected_preset=None, cursor=None):
    _, _, w, h = cv2.getWindowImageRect(WINDOW)
    image, camera_rect, rows, controls = render(
        frame, chord, practice, feedback, (w, h), fullscreen, calibrating,
        focus_bounds=focus_bounds, camera_rows=camera_rows, full_camera_view=full_camera_view, show_points=show_points,
        menu_open=menu_open, selected_preset=selected_preset,
    )
    if menu_open:
        controls = {name: rect for name, rect in controls.items() if name == "mode_menu" or name in PRACTICE_PRESETS}
    elif practice is not None:
        if practice.bpm <= MIN_BPM:
            controls.pop("tempo_down", None)
        if practice.bpm >= MAX_BPM:
            controls.pop("tempo_up", None)
    cv2.imshow(WINDOW, image)
    if cursor is not None:
        cursor.update(controls)
    return camera_rect, rows, controls


def calibrate(frame, chord, practice, fullscreen, camera_rows, cursor=None) -> dict | None:
    pts = []
    names = ("第 6 弦和琴枕的交點", "第 1 弦和琴枕的交點",
             "第 6 弦和第 5 格品絲的交點", "第 1 弦和第 5 格品絲的交點")
    camera_rect = None
    full_view_button = None
    full_camera_view = False
    h, w = frame.shape[:2]

    def on_mouse(ev, x, y, *_):
        nonlocal camera_rows, camera_rect, full_view_button, full_camera_view
        if ev != cv2.EVENT_LBUTTONDOWN or camera_rect is None or len(pts) >= len(names):
            return
        if full_view_button is not None:
            bx, by, bw, bh = full_view_button
            if bx <= x < bx + bw and by <= y < by + bh:
                camera_rows = (0, h)
                full_camera_view = True
                camera_rect = None  # Wait for the full view to be drawn before accepting clicks.
                full_view_button = None
                return
        left, top, shown_w, shown_h = camera_rect
        if left <= x < left + shown_w and top <= y < top + shown_h:
            first_row, last_row = camera_rows
            crop_h = last_row - first_row
            pts.append(((x - left) * w // shown_w, first_row + (y - top) * crop_h // shown_h))

    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while len(pts) < len(names) and window_open():
            image = frame.copy()
            for i, (x, y) in enumerate(pts, start=1):
                cv2.circle(image, (x, y), 7, ACCENT_BGR, -1, cv2.LINE_AA)
                draw_number(image, i, (x + 18, y - 14), 0.68, ACCENT_BGR, bold=False, visible_rows=camera_rows)
            hint = f"校正 {len(pts) + 1}/4　請點{names[len(pts)]}"
            camera_rect, _, controls = show_frame(
                image, chord, practice, hint, fullscreen, calibrating=True, camera_rows=camera_rows,
                full_camera_view=full_camera_view, cursor=cursor,
            )
            full_view_button = controls.get("full_view")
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


def mirror_corners(corners, width):
    return {name: (width - 1 - x, y) for name, (x, y) in corners.items()}


def draw_contact_pair(image, tip, contact, number):
    raw = tuple(round(float(x)) for x in tip)
    corrected = tuple(round(float(x)) for x in contact)
    black = (0, 0, 0)
    cv2.line(image, raw, corrected, WHITE, 1, cv2.LINE_AA)
    cv2.circle(image, raw, 6, black, 3, cv2.LINE_AA)
    cv2.circle(image, raw, 6, RAW_TIP_BLUE, 1, cv2.LINE_AA)
    cv2.circle(image, corrected, 4, black, -1, cv2.LINE_AA)
    cv2.circle(image, corrected, 2, ACCENT_BGR, -1, cv2.LINE_AA)
    draw_number(image, number, (raw[0] + 14, raw[1] - 10), 0.46, WHITE)


def target_world(board: Fretboard, string: int, fret: int):
    """Where the finger should land: just behind the fret wire (70% of the way into the cell)."""
    lo, hi = fret_distance(fret - 1, board.scale_mm), fret_distance(fret, board.scale_mm)
    u = float(lo + 0.7 * (hi - lo))
    return np.array([u, board.string_v(string, u)], dtype=np.float32)


def active_preset(practice, chord, guitar, mute):
    if practice is None:
        return "single_d" if chord == PRACTICE_PRESETS["single_d"].chord else None
    fallback = None
    for name, preset in PRACTICE_PRESETS.items():
        if (preset.mode, preset.strum) != (practice.mode, practice.strum):
            continue
        if (preset.guitar, preset.mute) == (guitar, mute):
            return name
        if fallback is None:
            fallback = name
    return fallback


def run(a, geometry_worker):
    if not MODEL.is_file():
        raise SystemExit(f"Missing hand tracking model: {MODEL}. Download it using demo/README.md.")
    cap = cv2.VideoCapture(0)
    camera_error = "Cannot read the default camera."
    if not cap.isOpened():
        cap.release()
        raise SystemExit(camera_error)
    lm = make_video_landmarker()
    song_practice = Practice(a.mode, a.bpm, a.strum)
    practice = None if a.chord else song_practice
    chord = a.chord or practice.step.chord
    fullscreen = True
    mirror = True
    show_points = a.show_points
    states = {f: FingerState(a.window, a.dwell) for f in FINGERS}
    guitar_name = a.guitar
    guitar = GUITARS[guitar_name]
    mute = a.mute
    menu_open = False
    tracker = None
    calibration_hint = "按 C 校正琴頸，再開始練習"
    lost_since = None
    t0, lat, hits = time.perf_counter(), [], {"frames": 0, "board": 0, "hand": 0, "all_ok": 0}
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1040, 704)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cursor = ButtonCursor(WINDOW) if cv2.currentUIFramework() == "WIN32" else None
    controls = {}
    rendered_at = t0

    def apply_preset(preset):
        nonlocal practice, chord, guitar_name, guitar, mute
        mute = preset.mute
        if guitar_name != preset.guitar:
            guitar_name = preset.guitar
            guitar = GUITARS[guitar_name]
            if tracker is not None:
                tracker.set_guitar(guitar)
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
        nonlocal menu_open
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
            if hit in SCOPE_LABELS:
                practice.set_scope(hit)
            elif hit in ("tempo_down", "tempo_up"):
                practice.change_bpm(BPM_STEP if hit == "tempo_up" else -BPM_STEP, rendered_at)

    cv2.setMouseCallback(WINDOW, on_practice_mouse)

    while True:
        ok, camera_frame = cap.read()
        if not ok:
            break
        now = time.perf_counter()
        ts_ms = int((now - t0) * 1000)
        h, w = camera_frame.shape[:2]
        tic = time.perf_counter()
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                           data=cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)), ts_ms)
        hand = None
        if res.hand_landmarks:
            hand = np.float32([(p.x * w, p.y * h) for p in res.hand_landmarks[0]])

        board = tracker.update(camera_frame, hand) if tracker is not None else None

        if board is not None:
            hits["board"] += 1
            lost_since = None
        elif lost_since is None:
            lost_since = now
        if practice is not None:
            if (lost_since is not None and now - lost_since >= 0.35
                    and practice.running_since is not None):
                practice.toggle_play(now)
            # Wait for calibration before starting the manual rhythm and its metronome.
            click = practice.tick(now) if tracker is not None else None
            if click is not None and not mute:
                Thread(target=play_click, args=(click,), daemon=True).start()
            if chord != practice.step.chord:
                chord = practice.step.chord
                for state in states.values():
                    state.reset()
        frame = cv2.flip(camera_frame, 1) if mirror else camera_frame.copy()
        view_hand = hand
        if mirror:
            if board is not None:
                board = Fretboard(mirror_corners(board.corners, w), **guitar)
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
            for finger, (string, fret) in CHORDS[chord].items():
                point = board.to_image([target_world(board, string, fret)])[0]
                targets[finger] = tuple(map(int, point))
                cv2.circle(markers, targets[finger], TARGET_RADIUS, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(markers, targets[finger], TARGET_RADIUS, WHITE, 1, cv2.LINE_AA)
                draw_number(markers, FINGER_NUMBER[finger], targets[finger], 0.43, WHITE, bold=False, outline=False)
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
            msg = "請讓按弦手的手掌和手腕入鏡"
        if board is None or hand is None:
            for s in states.values():
                s.reset()
        else:
            hits["hand"] += 1
            all_ok, feedback_ok, first_err = True, True, None
            for finger, (want_s, want_f) in CHORDS[chord].items():
                st = states[finger]
                u, v = board.to_world([contacts[finger]])[0]
                smooth_u, smooth_v, detected_correct, correct, show_error = st.observe(
                    float(u), float(v), want_s, want_f, now,
                    board.scale_mm, board.span_nut_mm, board.span_per_fret_mm,
                )
                all_ok &= detected_correct
                feedback_ok &= correct
                if markers is not None and not show_points:
                    p = tuple(map(int, board.to_image([(smooth_u, smooth_v)])[0]))
                    if correct:
                        cv2.circle(markers, targets[finger], TARGET_RADIUS, ACCENT_BGR, 2, cv2.LINE_AA)
                        cv2.circle(markers, p, 3, ACCENT_BGR, -1, cv2.LINE_AA)
                    elif show_error:
                        cv2.drawMarker(markers, p, RED, cv2.MARKER_TILTED_CROSS, 12, 2, cv2.LINE_AA)
                        cv2.arrowedLine(markers, p, targets[finger], RED, 1, cv2.LINE_AA, tipLength=0.22)
                    else:
                        cv2.circle(markers, p, 4, GREY, -1, cv2.LINE_AA)
                if show_error and first_err is None:
                    first_err = f"{FINGER_NAMES[finger]}移到第 {want_s} 弦、第 {want_f} 格"
            hits["all_ok"] += all_ok
            msg = "按弦位置正確，可以刷弦" if feedback_ok else (first_err or "保持指位，辨識中…")
        if markers is not None:
            cv2.addWeighted(frame, 1 - FINGER_MARK_OPACITY, markers, FINGER_MARK_OPACITY, 0, dst=frame)
        lat.append((time.perf_counter() - tic) * 1000)

        focus_bounds = None
        if fullscreen and tracker is not None:
            if tracker.lost_frames >= 3:
                # Show the whole camera while the player brings the neck back into view.
                focus_bounds = (0, h)
            else:
                focus_y = tracker.last_corners[:, 1]
                if hand is not None:
                    focus_y = np.concatenate((focus_y, hand[:, 1]))
                focus_bounds = (float(focus_y.min()), float(focus_y.max()))
        _, camera_rows, controls = show_frame(
            frame, chord, practice, msg, fullscreen, focus_bounds=focus_bounds, show_points=show_points,
            menu_open=menu_open, cursor=cursor,
            selected_preset=active_preset(practice, chord, guitar_name, mute),
        )
        rendered_at = now
        key = read_key(1)
        if key == EXIT_KEY or not window_open():
            break
        if key == "m":
            mirror = not mirror
        if key == "c":
            menu_open = False
            for state in states.values():
                state.reset()
            if practice is not None and practice.running_since is not None:
                practice.toggle_play(time.perf_counter())
            calibration_frame = cv2.flip(camera_frame, 1) if mirror else camera_frame
            c = calibrate(calibration_frame, chord, practice, fullscreen, camera_rows, cursor)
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
                    tracker = FretboardTracker(camera_frame, corners, hand, guitar, geometry_worker)
                except ValueError as exc:
                    tracker = None
                    calibration_hint = f"校正未成功：{exc}"
        if practice is not None and key == " ":
            if practice.mode == "manual":
                if practice.complete:
                    practice.reset()
                else:
                    practice.move(1)
            elif board is not None:
                practice.toggle_play(time.perf_counter())
        elif practice is None and key in CHORD_KEYS:
            chord = CHORD_KEYS[key]
            for s in states.values():
                s.reset()

    if tracker is not None:
        tracker.reset_geometry_search()
    cap.release()
    lm.close()
    if cursor is not None:
        cursor.close()
    cv2.destroyAllWindows()
    if not hits["frames"]:
        raise SystemExit(camera_error)
    lat = np.array(lat[5:] or lat)  # skip warm-up frames
    stats = {"frames": hits["frames"], "board_tracked": hits["board"],
             "hand_detected": hits["hand"], "chord_all_correct": hits["all_ok"],
             "latency_ms_mean": round(float(lat.mean()), 1), "latency_ms_p95": round(float(np.percentile(lat, 95)), 1)}
    print(json.dumps(stats))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--guitar", choices=GUITARS, default="steel")
    ap.add_argument("--chord", choices=list(CHORDS), help="open the single-chord test instead of the chorus")
    ap.add_argument("--mode", choices=["manual", "slow"], default="manual")
    ap.add_argument("--strum", choices=["beginner", "standard"], default="beginner",
                    help="chorus strum pattern: one downstroke per beat (default) or down/up pattern")
    ap.add_argument("--bpm", type=int, default=DEFAULT_BPM,
                    help=f"initial practice tempo, {MIN_BPM}-{MAX_BPM} (default: {DEFAULT_BPM})")
    ap.add_argument("--mute", action="store_true", help="keep the visual beat and mute the metronome")
    ap.add_argument("--k", type=float, default=0.0, help="contact-point correction (default: 0, off)")
    ap.add_argument("--show-points", action="store_true", help="compare raw fingertips and corrected contact points")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="frames to average")
    ap.add_argument("--dwell", type=float, default=DEFAULT_DWELL,
                    help=f"seconds of stillness required alongside {WRONG_FRAMES_FOR_HINT} consecutive wrong frames")
    args = ap.parse_args()
    if not MIN_BPM <= args.bpm <= MAX_BPM:
        ap.error(f"--bpm must be between {MIN_BPM} and {MAX_BPM}")
    if args.window < 1:
        ap.error("--window must be a positive integer")
    with ThreadPoolExecutor(max_workers=1) as geometry_worker:
        run(args, geometry_worker)
