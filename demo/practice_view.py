"""Windows practice screen. Keep the video and its overlays in camera coordinates."""
import os
from functools import lru_cache
from math import ceil, floor, isfinite
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from chorus import BAR_COUNT, MAX_BPM, MIN_BPM, TITLE
from fretcoach import CHORDS, FINGER_NAMES


WIDTH = 960
HEADER_HEIGHT = 220
VIDEO_HEIGHT = 456
FOOTER_HEIGHT = 112
FULLSCREEN_LAYOUT_HEIGHT = 1100
CARD = (0, 0, 0, 84)
ACTIVE_CARD = (255, 193, 96, 38)
BAND_OPACITY = 0.55
INK = "#fff8ef"
SOFT = "#e3e9ed"
ACCENT = (255, 193, 96)
ACCENT_BGR = ACCENT[::-1]
DARK = (42, 28, 16)
FINGER_NUMBER = {"index": 1, "middle": 2, "ring": 3, "pinky": 4}
CHORD_SHORTCUTS = tuple(zip("123456", ("C", "G", "Am", "Em", "F", "D")))
COMMON_SHORTCUTS = "C 校正　M 鏡像　Esc 離開"
CALIBRATION_SHORTCUTS = "C 取消校正　Esc 離開"
STRINGS = {
    "C": "x32010", "G": "320003", "Am": "x02210",
    "Em": "022000", "F": "xx321x", "D7": "xx0212",
    "D": "xx0232", "A": "x02220", "E": "022100", "Dm": "xx0231",
}


@lru_cache(maxsize=None)
def font(size):
    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in ("msjhbd.ttc", "mingliu.ttc"):
        path = fonts / name
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    raise SystemExit("Install the Windows Microsoft JhengHei or MingLiU font to display the Chinese practice screen.")


def text(draw, x, y, value, size=23, color=INK, anchor="lm"):
    draw.text((x, y), value, font=font(size), fill=color, anchor=anchor)


def chord_card(draw, x, width, chord, current, *, single=False):
    bottom = 211 if single else 180
    draw.rounded_rectangle((x, 65, x + width, bottom), radius=12,
                           fill=ACTIVE_CARD if current else CARD,
                           outline=ACCENT if current else None, width=2)
    color = ACCENT if current else SOFT
    text(draw, x + 18, 88, "目前和弦" if current else "下一個", color=color)
    if chord is None:
        text(draw, x + 18, 132, "副歌結尾", size=25)
        return
    chord_size = 72 if single else (62 if current else 52)
    text(draw, x + 16, 150 if single else 136, chord, size=chord_size)

    spacing = 23 if single else 18
    fret_height = 25 if single else 19
    grid_x, grid_y = x + width - 18 - 5 * spacing, 108
    for i, state in enumerate(STRINGS[chord]):
        pos = grid_x + i * spacing
        draw.line((pos, grid_y, pos, grid_y + 3 * fret_height), fill=SOFT, width=1)
        if state == "x":
            text(draw, pos, grid_y - 9, "×", size=15, color=SOFT, anchor="mm")
        elif state == "0":
            draw.ellipse((pos - 3, grid_y - 12, pos + 3, grid_y - 6), outline=SOFT)
    for i in range(4):
        y = grid_y + i * fret_height
        draw.line((grid_x, y, grid_x + 5 * spacing, y), fill=SOFT, width=2 if i == 0 else 1)
    for finger, (string, fret) in CHORDS[chord].items():
        pos = grid_x + (6 - string) * spacing
        y = grid_y + (fret - 1) * fret_height + fret_height // 2
        radius = 10 if single else 8
        draw.ellipse((pos - radius, y - radius, pos + radius, y + radius), fill=ACCENT if current else SOFT)
        text(draw, pos, y, str(FINGER_NUMBER[finger]), size=16 if single else 13, color=DARK, anchor="mm")


def chord_shortcuts(draw, start, end, chord):
    text(draw, start, 84, "上排數字鍵選和弦", size=24)
    stride = (end - start) // len(CHORD_SHORTCUTS)
    for i, (key, name) in enumerate(CHORD_SHORTCUTS):
        left = start + i * stride
        right = left + stride - 6
        middle = (left + right) // 2
        selected = name == chord
        draw.rounded_rectangle((left, 105, right, 211), radius=8, fill=ACCENT if selected else CARD)
        text(draw, middle, 134, key, size=24, color=DARK if selected else SOFT, anchor="mm")
        text(draw, middle, 167, name, size=29, color=DARK if selected else INK, anchor="mm")


def tempo_buttons(panel_width):
    return (panel_width - 244, 8, 50, 46), (panel_width - 74, 8, 50, 46)


def draw_tempo(draw, panel_width, bpm):
    minus, plus = tempo_buttons(panel_width)
    center = (minus[0] + plus[0] + plus[2]) // 2
    text(draw, center, 31, f"{bpm} BPM", size=25, anchor="mm")
    for rect, symbol, available in ((minus, "−", bpm > MIN_BPM), (plus, "+", bpm < MAX_BPM)):
        x, y, w, h = rect
        draw.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=8, fill=CARD,
                               outline=SOFT if available else (144, 144, 144, 120))
        text(draw, x + w // 2, y + h // 2, symbol, size=32,
             color=ACCENT if available else (192, 192, 192, 130), anchor="mm")


@lru_cache(maxsize=64)
def header(panel_width, chord, upcoming, bar, split_beat, half_beat, mode, mode_label, status,
           shortcuts, rhythm=(), strum_label="", flash=None, bpm=None):
    panel = Image.new("RGBA", (panel_width, HEADER_HEIGHT))
    draw = ImageDraw.Draw(panel)
    if mode == "single":
        text(draw, 24, 32, "FretCoach 指法測試", size=38)
        text(draw, panel_width - 24, 21, mode_label, color=ACCENT, anchor="rm")
        text(draw, panel_width - 24, 47, shortcuts, size=20, color=SOFT, anchor="rm")
        width = round((panel_width - 48) * 0.32)
        chord_card(draw, 24, width, chord, True, single=True)
        chord_shortcuts(draw, 40 + width, panel_width - 24, chord)
    else:
        text(draw, 24, 21, f"〈{TITLE}〉副歌", size=34)
        text(draw, 24, 48, shortcuts, size=18, color=SOFT)
        draw_tempo(draw, panel_width, bpm)
        status_right = tempo_buttons(panel_width)[0][0] - 20
        text(draw, status_right, 21, mode_label, color=ACCENT, anchor="rm")
        text(draw, status_right, 46, status, size=19, color=SOFT, anchor="rm")
        body = panel_width - 72
        current_w, next_w = round(body * 0.28), round(body * 0.23)
        chord_card(draw, 24, current_w, chord, True)
        chord_card(draw, 36 + current_w, next_w, upcoming, False)
        draw_rhythm(draw, 48 + current_w + next_w, panel_width - 24, bar, split_beat, half_beat,
                    rhythm, strum_label, flash)
        text(draw, 24, 204, "換和弦進度" if mode == "slow" else "循環拍數", size=20, color=SOFT)
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGBA2BGRA)


def draw_rhythm(draw, left, right, bar, split_beat, half_beat, rhythm, strum_label, flash):
    text(draw, left, 84, strum_label, size=22)
    light_x = left + ceil(font(22).getlength(strum_label)) + 20
    draw.ellipse((light_x - 11, 73, light_x + 11, 95),
                 fill=ACCENT if flash else CARD, outline=ACCENT if flash else SOFT, width=2)
    if flash:
        text(draw, light_x, 84, flash, size=17, color=DARK, anchor="mm")
    text(draw, light_x + 17, 84, "亮就刷", size=17, color=ACCENT if flash else SOFT)
    label = f"第 {bar:02d} / {BAR_COUNT} 小節"
    if split_beat is not None:
        label += f" · 第 {split_beat + 1}–{split_beat + 2} 拍"
    text(draw, right, 84, label, size=19, color=SOFT, anchor="rm")
    stride = (right - left + 6) // len(rhythm)
    for i, stroke in enumerate(rhythm):
        x = left + i * stride
        middle = x + (stride - 6) // 2
        selected = i == half_beat
        strike = selected and flash is not None
        in_chord = split_beat is None or split_beat <= i // 2 < split_beat + 2
        tone = DARK if strike else (INK if in_chord else SOFT)
        draw.rounded_rectangle((x, 103, x + stride - 6, 157), radius=8,
                               fill=ACCENT if strike else CARD, outline=ACCENT if selected else None)
        text(draw, middle, 130, stroke, size=35, color=tone, anchor="mm")
        text(draw, middle, 172, str(i // 2 + 1) if i % 2 == 0 else "&",
             size=18, color=ACCENT if selected else SOFT, anchor="mm")


def draw_chord_progress(screen, practice):
    step = practice.step
    elapsed = practice.chord_elapsed_beats
    active = practice.half_beat is not None
    track = (0, 0, 0, 100)
    pulse = (56, 84, 126, 230)
    fill = (*ACCENT_BGR, 255)
    muted = (237, 233, 227, 255)
    left, gap = 134, 6
    width = screen.shape[1] - left - 24
    for beat in range(step.beats):
        x0 = left + beat * (width + gap) // step.beats
        x1 = left + (beat + 1) * (width + gap) // step.beats - gap
        current = active and beat == floor(elapsed)
        cv2.rectangle(screen, (x0, 192), (x1 - 1, 215), pulse if current else track, -1)
        pixels = round((x1 - x0) * max(0.0, min(1.0, elapsed - beat)))
        if pixels:
            cv2.rectangle(screen, (x0, 192), (x0 + pixels - 1, 215), fill, -1)
        center = (x0 + x1) // 2
        color = (*DARK[::-1], 255) if x0 + pixels >= center else (fill if current else muted)
        cv2.putText(screen, str(step.beat + beat + 1), (center - 6, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)


@lru_cache(maxsize=16)
def calibration_header(panel_width, instruction):
    panel = Image.new("RGBA", (panel_width, 58))
    draw = ImageDraw.Draw(panel)
    text(draw, 24, 29, instruction, size=30, color=ACCENT)
    text(draw, panel_width - 24, 29, CALIBRATION_SHORTCUTS, size=20, color=SOFT, anchor="rm")
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGBA2BGRA)


@lru_cache(maxsize=128)
def footer(panel_width, lyric, feedback, full_view_button, show_points, strum_hint, finger_guide):
    panel = Image.new("RGBA", (panel_width, FOOTER_HEIGHT))
    draw = ImageDraw.Draw(panel)
    badge_font = font(34)
    badge_box = badge_font.getbbox(strum_hint) if strum_hint else None
    badge_width = ceil(badge_font.getlength(strum_hint)) + 40 if badge_box else 0
    badge_right = panel_width - 24
    badge_left = badge_right - badge_width
    badge_center_y = 30
    feedback_size = 27
    if strum_hint and feedback:
        available = panel_width - 48 - badge_width - 16
        natural_width = font(feedback_size).getlength(feedback)
        if natural_width > available:
            feedback_size = max(1, int(feedback_size * available / natural_width))
    text(draw, 24, 30, feedback, size=feedback_size, color=ACCENT)
    if show_points:
        legend = "藍圈：原始指尖　橘點：補償後　1 食指　2 中指　3 無名指　4 小指"
        text(draw, panel_width // 2, 80, legend, size=23, anchor="mm")
    elif lyric:
        text(draw, panel_width // 2, 80, lyric, size=37, anchor="mm")
    elif finger_guide:
        text(draw, 24, 80, finger_guide, size=23, color=INK)
    if full_view_button is not None:
        x, y, w, h = full_view_button
        draw.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=8, fill=CARD, outline=SOFT)
        text(draw, x + w // 2, y + h // 2, "查看完整畫面", size=23, anchor="mm")
    elif badge_box:
        left, top, right, bottom = badge_box
        draw.rounded_rectangle((badge_left, badge_center_y - 26, badge_right, badge_center_y + 26),
                               radius=10, fill=ACCENT)
        draw.text(((badge_left + badge_right - left - right) // 2, badge_center_y - (top + bottom) // 2),
                  strum_hint, font=badge_font, fill=DARK)
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGBA2BGRA)


def render(frame, chord, practice, feedback, window_size, fullscreen, calibrating=False, *,
           focus_bounds=None, camera_rows=None, full_camera_view=False, show_points=False):
    """Return the window image, camera rectangle, source rows and clickable controls."""
    width, height = window_size
    if width < 3 or height < 3:
        width, height = WIDTH, HEADER_HEIGHT + VIDEO_HEIGHT + FOOTER_HEIGHT
    layout_height = FULLSCREEN_LAYOUT_HEIGHT if fullscreen else HEADER_HEIGHT + VIDEO_HEIGHT + FOOTER_HEIGHT
    scale = min(width / WIDTH, height / layout_height)
    panel_width = max(WIDTH, min(1600, int(width * 0.94 / scale)))
    overlay = fullscreen and not full_camera_view
    full_view_button = (panel_width - 220, 6, 196, 36) if calibrating and overlay else None
    lyric = ""
    strum_hint = ""
    finger_guide = ""
    if not calibrating:
        played = [6 - index for index, fret in enumerate(STRINGS[chord]) if fret != "x"]
        strum_hint = f"刷第 {played[0]}～{played[-1]} 弦"
    status = ""
    shortcuts = COMMON_SHORTCUTS
    if calibrating:
        top = calibration_header(panel_width, feedback)
        feedback = ""
    elif practice is None:
        finger_guide = "　".join(f"{FINGER_NAMES[finger]} {string}弦{fret}格"
                                for finger, (string, fret) in CHORDS[chord].items())
        top = header(panel_width, chord, None, None, None, None, "single", "單一和弦", "", shortcuts)
    else:
        current = practice.step
        following = practice.upcoming
        if practice.complete:
            status = "副歌完成"
            space_action = "重練副歌"
        elif practice.mode == "manual":
            space_action = "下一個和弦" if following is not None else "完成副歌"
        else:
            space_action = "開始／暫停"
            if practice.running_since is None:
                status = "已暫停" if practice.last_beat is not None else "等待開始"
            elif practice.position < 0:
                status = f"預備拍  {5 + floor(practice.position)} / 4"
            else:
                status = "跟拍中"
        shortcuts = f"空白鍵 {space_action}　{shortcuts}"
        title = "手動練習" if practice.mode == "manual" else "慢速跟拍"
        beginner = practice.strum == "beginner"
        top = header(panel_width, chord, following.chord if following else None, current.bar,
                     current.beat if current.beats == 2 else None,
                     practice.half_beat, practice.mode, title, status, shortcuts,
                     practice.rhythm, "入門下刷" if beginner else "上下刷", practice.strum_flash, practice.bpm)
        lyric = practice.current_lyric
        top = top.copy()
        draw_chord_progress(top, practice)

    bottom = footer(panel_width, lyric, feedback, full_view_button,
                    show_points and not calibrating, strum_hint, finger_guide)
    top_h = max(1, round(top.shape[0] * scale))
    bottom_h = max(1, round(bottom.shape[0] * scale))
    screen = np.zeros((height, width, 3), dtype=np.uint8)
    camera_top = 0 if overlay else top_h
    camera_area = screen if overlay else screen[top_h:-bottom_h]
    if camera_rows is None:
        camera_rows = (focus_camera_rows(frame.shape[:2], camera_area.shape[:2], focus_bounds)
                       if overlay else (0, frame.shape[0]))
    first_row, last_row = camera_rows
    x, y, camera_w, camera_h = place_image(frame[first_row:last_row], camera_area)
    top_band, bottom_band = screen[:top_h], screen[-bottom_h:]
    if overlay:
        for band in (top_band, bottom_band):
            cv2.convertScaleAbs(band, dst=band, alpha=1 - BAND_OPACITY)
    header_placement = place_image(top, top_band)
    footer_x, footer_y, footer_w, footer_h = place_image(bottom, bottom_band)
    controls = {}
    if full_view_button is not None:
        controls["full_view"] = map_control(full_view_button, (panel_width, FOOTER_HEIGHT),
                                           (footer_x, height - bottom_h + footer_y, footer_w, footer_h))
    if practice is not None and not calibrating:
        for name, rect in zip(("tempo_down", "tempo_up"), tempo_buttons(panel_width)):
            controls[name] = map_control(rect, (panel_width, HEADER_HEIGHT), header_placement)
    return screen, (x, y + camera_top, camera_w, camera_h), camera_rows, controls


def map_control(rect, source_size, placement):
    x, y, w, h = rect
    src_w, src_h = source_size
    left, top, dst_w, dst_h = placement
    x0, x1 = (round(edge * dst_w / src_w) for edge in (x, x + w))
    y0, y1 = (round(edge * dst_h / src_h) for edge in (y, y + h))
    return left + x0, top + y0, x1 - x0, y1 - y0


def focus_camera_rows(source_shape, destination_shape, focus_bounds):
    """Choose a vertical crop that leaves the focus area in frame."""
    height, width = source_shape
    dest_h, dest_w = destination_shape
    scale = min(dest_w / width, 1.35 * dest_h / height)
    crop_h = min(height, ceil(dest_h / scale))
    if crop_h >= height:
        return 0, height

    if focus_bounds is None:
        top = round(0.72 * (height - crop_h))
    else:
        first, last = focus_bounds
        if not (isfinite(first) and isfinite(last) and 0 <= last and first < height and first <= last):
            return 0, height
        margin = round(height * 0.065)
        first = max(0, floor(first) - margin)
        last = min(height, ceil(last) + margin + 1)
        crop_h = max(crop_h, last - first)
        if crop_h >= height:
            return 0, height
        top = (first + last - crop_h) // 2

    top = max(0, min(top, height - crop_h))
    return top, top + crop_h


def place_image(image, destination):
    """Center an image at its native aspect ratio and return its occupied rectangle."""
    height, width = destination.shape[:2]
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    scaled_w, scaled_h = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (width - scaled_w) // 2, (height - scaled_h) // 2
    region = destination[y:y + scaled_h, x:x + scaled_w]
    resized = cv2.resize(image, (scaled_w, scaled_h))
    if resized.shape[2] == 4:
        alpha = resized[:, :, 3].astype(np.float32) / 255
        cv2.blendLinear(resized[:, :, :3], region, alpha, 1 - alpha, dst=region)
    else:
        region[:] = resized
    return x, y, scaled_w, scaled_h
