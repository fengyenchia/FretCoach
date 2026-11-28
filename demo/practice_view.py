"""Windows practice screen. Keep the video and its overlays in camera coordinates."""
from functools import lru_cache
from math import ceil, floor, isfinite

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw

from chorus import MAX_BPM, MIN_BPM, PRACTICE_PRESETS, TITLE
from fretcoach import CHORDS, FINGER_NAMES, draw_number, fret_distance
from typography import font


WIDTH = 960
HEADER_HEIGHT = 220
VIDEO_HEIGHT = 456
FOOTER_HEIGHT = 112
FULLSCREEN_LAYOUT_HEIGHT = 1100
PANEL_PADDING = 40
HEADER_TOP_PADDING = 16
TEXT_STROKE = 1
MENU_WIDTH = 480
MENU_PADDING = 12
MENU_ROW_HEIGHT = 49
CARD = (0, 0, 0, 50)
HEADER_OPACITY = 0.72
FOOTER_OPACITY = 0.55
INK = "#fff8ef"
MUTED_INK = "#d9cfc4"
SOFT = "#e3e9ed"
DARK = (42, 28, 16)

# Edit these colors as #RRGGBB. OpenCV receives the converted BGR values.
ACCENT = "#FFE460"
ACTIVE_CARD = "#FFE460"
STRUM_GUIDE = "#BDA638"
STRUM_TRAIL = "#DDC446"

ACTIVE_CARD_FILL = (*ImageColor.getrgb(ACTIVE_CARD), 0x26)
ACCENT_BGR = ImageColor.getrgb(ACCENT)[::-1]
STRUM_GUIDE_BGR = ImageColor.getrgb(STRUM_GUIDE)[::-1]
STRUM_TRAIL_BGR = ImageColor.getrgb(STRUM_TRAIL)[::-1]

FINGER_NUMBER = {"index": 1, "middle": 2, "ring": 3, "pinky": 4}
CHORD_SHORTCUTS = tuple(zip("123456", ("C", "G", "Am", "Em", "F", "D")))
COMMON_SHORTCUTS = "C 校正　M 鏡像　Esc 離開"
CALIBRATION_SHORTCUTS = "C 取消校正　Esc 離開"
SCOPE_LABELS = {"chorus": "副歌", "full_song": "整首"}
STRINGS = {
    "C": "x32010", "G": "320003", "Am": "x02210",
    "Em": "022000", "F": "xx321x", "D7": "xx0212",
    "D": "xx0232", "A": "x02220", "E": "022100", "Dm": "xx0231",
}


def played_strings(chord):
    return tuple(6 - index for index, state in enumerate(STRINGS[chord]) if state != "x")


def draw_strum_strings(frame, board, chord, *, sweep=None):
    # Stay near the nut so the guides don't cover the finger targets near the fret wires.
    first_fret = float(fret_distance(1, board.scale_mm))
    start, end = 0.10 * first_fret, 0.53 * first_fret
    strings = played_strings(chord)
    active_index = -1
    if sweep is not None:
        stroke, progress = sweep
        if stroke == "↑":
            strings = strings[::-1]
        active_index = min(len(strings) - 1, int(progress * len(strings)))
    for index, string in enumerate(strings):
        points = board.to_image([[start, board.string_v(string, start)],
                                 [end, board.string_v(string, end)]])
        a, b = (tuple(point) for point in np.rint(points).astype(int))
        if index == active_index:
            cv2.line(frame, a, b, (24, 24, 24), 5, cv2.LINE_AA)
            cv2.line(frame, a, b, ACCENT_BGR, 3, cv2.LINE_AA)
        else:
            # The dim trail still shows the direction when video frames are skipped.
            color = STRUM_TRAIL_BGR if index < active_index else STRUM_GUIDE_BGR
            cv2.line(frame, a, b, color, 2, cv2.LINE_AA)


def text(draw, x, y, value, size=23, color=INK, anchor="lm", *, bold=True):
    draw.text((x, y), value, font=font(size), fill=color, anchor=anchor,
              stroke_width=TEXT_STROKE if bold else 0)


def text_width(value, size, *, bold=True):
    return ceil(font(size).getlength(value)) + (2 * TEXT_STROKE if bold else 0)


def fit_font_size(value, size, available, *, bold=True):
    return max(1, min(size, floor(size * available / text_width(value, size, bold=bold))))


def chord_card(draw, x, width, chord, current):
    draw.rounded_rectangle((x, 65, x + width, 180), radius=12,
                           fill=ACTIVE_CARD_FILL if current else CARD,
                           outline=ACCENT if current else None, width=2)
    inset = 22
    if current:
        text(draw, x + inset, 88, "目前和弦", size=25, bold=False)
    if chord is None:
        text(draw, x + inset, 132, "結束", size=27, bold=False)
        return

    spacing = 18
    fret_height = 19
    grid_x, grid_y = x + width - inset - 5 * spacing, 108
    chord_space = grid_x - (x + inset) - 12
    text(draw, x + inset, 136, chord, size=fit_font_size(chord, 62 if current else 52, chord_space))
    for i, state in enumerate(STRINGS[chord]):
        pos = grid_x + i * spacing
        draw.line((pos, grid_y, pos, grid_y + 3 * fret_height), fill=SOFT, width=1)
        if state == "x":
            text(draw, pos, grid_y - 9, "×", size=17, anchor="mm", bold=False)
        elif state == "0":
            draw.ellipse((pos - 4, grid_y - 13, pos + 4, grid_y - 5), outline=INK)
    for i in range(4):
        y = grid_y + i * fret_height
        draw.line((grid_x, y, grid_x + 5 * spacing, y), fill=SOFT, width=2 if i == 0 else 1)
    for finger, (string, fret) in CHORDS[chord].items():
        pos = grid_x + (6 - string) * spacing
        y = grid_y + (fret - 1) * fret_height + fret_height // 2
        radius = 8
        draw.ellipse((pos - radius, y - radius, pos + radius, y + radius), fill=ACCENT if current else SOFT)
        text(draw, pos, y, str(FINGER_NUMBER[finger]), size=17, color=DARK, anchor="mm", bold=False)


def chord_shortcuts(draw, start, end, chord):
    text(draw, start, 84, "上排數字鍵選和弦", size=26, bold=False)
    stride = (end - start) // len(CHORD_SHORTCUTS)
    for i, (key, name) in enumerate(CHORD_SHORTCUTS):
        left = start + i * stride
        right = left + stride - 6
        middle = (left + right) // 2
        selected = name == chord
        draw.rounded_rectangle((left, 103, right, 180), radius=8, fill=ACCENT if selected else CARD)
        text(draw, middle, 124, key, size=27, color=DARK if selected else INK, anchor="mm", bold=False)
        text(draw, middle, 153, name, size=29, color=DARK if selected else INK, anchor="mm")


def mode_button(panel_width):
    return panel_width - PANEL_PADDING - 112, 8, 112, 46


def tempo_buttons(panel_width):
    right = mode_button(panel_width)[0] - 12
    return (right - 220, 8, 50, 46), (right - 50, 8, 50, 46)


def draw_mode_button(draw, panel_width, expanded):
    x, y, w, h = mode_button(panel_width)
    draw.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=8, fill=CARD,
                           outline=ACCENT if expanded else SOFT)
    text(draw, x + 18, y + h // 2, "模式", size=25, bold=False)
    cx, cy = x + w - 26, y + h // 2
    offset = -4 if expanded else 4
    draw.line(((cx - 7, cy - offset), (cx, cy + offset), (cx + 7, cy - offset)), fill=INK, width=2)


@lru_cache(maxsize=len(PRACTICE_PRESETS) + 1)
def mode_menu(selected):
    height = 2 * MENU_PADDING + MENU_ROW_HEIGHT * len(PRACTICE_PRESETS)
    panel = Image.new("RGBA", (MENU_WIDTH, height))
    draw = ImageDraw.Draw(panel)
    draw.rounded_rectangle((0, 0, MENU_WIDTH - 1, height - 1), radius=12,
                           fill=(25, 24, 23, 248), outline=(115, 101, 85))
    for index, (name, preset) in enumerate(PRACTICE_PRESETS.items()):
        top = MENU_PADDING + index * MENU_ROW_HEIGHT
        active = name == selected
        if active:
            draw.rounded_rectangle((MENU_PADDING, top, MENU_WIDTH - MENU_PADDING - 1, top + MENU_ROW_HEIGHT - 2),
                                   radius=7, fill=ACCENT)
        text(draw, MENU_PADDING + 18, top + MENU_ROW_HEIGHT // 2, preset.label, size=25,
             color=DARK if active else INK, bold=False)
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGBA2BGRA)


def draw_tempo(draw, panel_width, bpm):
    minus, plus = tempo_buttons(panel_width)
    center = (minus[0] + plus[0] + plus[2]) // 2
    label = f"{bpm} BPM"
    label_space = plus[0] - (minus[0] + minus[2]) - 6
    text(draw, center, 31, label, size=fit_font_size(label, 27, label_space, bold=False),
         anchor="mm", bold=False)
    for rect, is_plus, available in ((minus, False, bpm > MIN_BPM), (plus, True, bpm < MAX_BPM)):
        x, y, w, h = rect
        draw.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=8, fill=CARD,
                               outline=SOFT if available else (144, 144, 144, 120))
        cx, cy = x + w // 2, y + h // 2
        color = ACCENT if available else (192, 192, 192, 130)
        draw.line((cx - 8, cy, cx + 8, cy), fill=color, width=3)
        if is_plus:
            draw.line((cx, cy - 8, cx, cy + 8), fill=color, width=3)


def scope_buttons(panel_width):
    left = panel_width // 2 - 112
    _, control_top, _, control_height = mode_button(panel_width)
    tab_height = 34
    top = control_top + (control_height - tab_height) // 2
    return {scope: (left + i * 100, top, 92, tab_height) for i, scope in enumerate(SCOPE_LABELS)}


def draw_scopes(draw, panel_width, selected):
    for scope, (x, y, w, h) in scope_buttons(panel_width).items():
        active = scope == selected
        draw.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=8,
                               fill=ACCENT if active else CARD, outline=None if active else SOFT)
        text(draw, x + w // 2, y + h // 2, SCOPE_LABELS[scope], size=23,
             color=DARK if active else INK, anchor="mm", bold=False)


@lru_cache(maxsize=64)
def header(panel_width, chord, upcoming, bar, split_beat, half_beat, mode, mode_label, status,
           rhythm=(), flash=None, bpm=None, scope=None, bar_count=0, menu_open=False):
    panel = Image.new("RGBA", (panel_width, HEADER_HEIGHT))
    draw = ImageDraw.Draw(panel)
    draw_mode_button(draw, panel_width, menu_open)
    _, control_top, _, control_height = mode_button(panel_width)
    title_y = control_top + control_height // 2
    title = "FretCoach" if mode == "single" else TITLE
    text(draw, PANEL_PADDING, title_y, title, size=34)
    mode_x = PANEL_PADDING + text_width(title, 34) + 24
    mode_size = 23
    text(draw, mode_x, title_y, mode_label, size=mode_size, bold=False)
    if status:
        status_size = 20
        status_x = mode_x + text_width(mode_label, mode_size, bold=False) + 16
        scope_left = scope_buttons(panel_width)["chorus"][0]
        if status_x + text_width(status, status_size, bold=False) + 12 <= scope_left:
            text(draw, status_x, title_y, status, size=status_size, bold=False)
        else:
            text(draw, mode_x, title_y + 20, status, size=status_size, bold=False)
    right = panel_width - PANEL_PADDING
    gap = 12
    body = right - PANEL_PADDING - 2 * gap
    current_w = round(body * 0.28)
    chord_card(draw, PANEL_PADDING, current_w, chord, True)
    next_x = PANEL_PADDING + current_w + gap
    if mode == "single":
        chord_shortcuts(draw, next_x, right, chord)
    else:
        draw_scopes(draw, panel_width, scope)
        draw_tempo(draw, panel_width, bpm)
        next_w = round(body * 0.24)
        chord_card(draw, next_x, next_w, upcoming, False)
        draw_rhythm(draw, next_x + next_w + gap, right, bar, bar_count, split_beat, half_beat,
                    rhythm, flash)
        text(draw, PANEL_PADDING, 204, "換和弦進度" if mode == "slow" else "循環拍數",
             size=22, bold=False)
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGBA2BGRA)


def draw_rhythm(draw, left, right, bar, bar_count, split_beat, half_beat, rhythm, flash):
    label = f"第 {bar:02d} / {bar_count} 小節"
    if split_beat is not None:
        label += f" · 第 {split_beat + 1}–{split_beat + 2} 拍"
    label_size = fit_font_size(label, 23, right - left, bold=False)
    text(draw, right, 84, label, size=label_size, anchor="rm", bold=False)
    stride = (right - left + 6) // len(rhythm)
    for i, stroke in enumerate(rhythm):
        x = left + i * stride
        middle = x + (stride - 6) // 2
        selected = i == half_beat
        strike = selected and flash is not None
        in_chord = split_beat is None or split_beat <= i // 2 < split_beat + 2
        tone = DARK if strike else (INK if in_chord else MUTED_INK)
        draw.rounded_rectangle((x, 103, x + stride - 6, 157), radius=8,
                               fill=ACCENT if strike else CARD, outline=ACCENT if selected else None)
        text(draw, middle, 130, stroke, size=35, color=tone, anchor="mm", bold=False)
        text(draw, middle, 172, str(i // 2 + 1) if i % 2 == 0 else "&",
             size=21, color=ACCENT if selected else INK, anchor="mm", bold=False)


def draw_chord_progress(screen, practice):
    step = practice.step
    elapsed = practice.chord_elapsed_beats
    active = practice.half_beat is not None
    track = (0, 0, 0, 100)
    pulse = (56, 84, 126, 230)
    fill = (*ACCENT_BGR, 255)
    normal = (*ImageColor.getrgb(INK)[::-1], 255)
    left, gap = PANEL_PADDING + 118, 6
    width = screen.shape[1] - left - PANEL_PADDING
    for beat in range(step.beats):
        x0 = left + beat * (width + gap) // step.beats
        x1 = left + (beat + 1) * (width + gap) // step.beats - gap
        current = active and beat == floor(elapsed)
        cv2.rectangle(screen, (x0, 192), (x1 - 1, 215), pulse if current else track, -1)
        pixels = round((x1 - x0) * max(0.0, min(1.0, elapsed - beat)))
        if pixels:
            cv2.rectangle(screen, (x0, 192), (x0 + pixels - 1, 215), fill, -1)
        center = (x0 + x1) // 2
        color = (*DARK[::-1], 255) if x0 + pixels >= center else (fill if current else normal)
        draw_number(screen, step.beat + beat + 1, (center, 204), 0.69, color, bold=False, outline=False)


@lru_cache(maxsize=16)
def shortcut_overlay(shortcuts):
    width, height = max(560, text_width(shortcuts, 21, bold=False) + 48), 60
    panel = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(panel)
    size = fit_font_size(shortcuts, 24, width - 48, bold=False)
    x, y = width // 2, height // 2
    draw.text((x + 1, y + 2), shortcuts, font=font(size), fill=(0, 0, 0, 145), anchor="mm")
    text(draw, x, y, shortcuts, size=size, anchor="mm", bold=False)
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGBA2BGRA)


@lru_cache(maxsize=16)
def calibration_header(panel_width, instruction):
    panel = Image.new("RGBA", (panel_width, 58))
    draw = ImageDraw.Draw(panel)
    right = panel_width - PANEL_PADDING
    shortcut_size = 23
    available = right - PANEL_PADDING - text_width(CALIBRATION_SHORTCUTS, shortcut_size, bold=False) - 24
    text(draw, PANEL_PADDING, 29, instruction, size=fit_font_size(instruction, 30, available, bold=False),
         color=ACCENT, bold=False)
    text(draw, right, 29, CALIBRATION_SHORTCUTS, size=shortcut_size, anchor="rm", bold=False)
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGBA2BGRA)


def centered_lines(draw, x, y, lines, size, color=INK, anchor="lm", *, bold=True):
    spacing = size + 7
    top = y - (len(lines) - 1) * spacing / 2
    for index, line in enumerate(lines):
        text(draw, x, top + index * spacing, line, size=size, color=color, anchor=anchor, bold=bold)


@lru_cache(maxsize=128)
def footer(panel_width, lyric, feedback, full_view_button, show_points, finger_guide):
    panel = Image.new("RGBA", (panel_width, FOOTER_HEIGHT))
    draw = ImageDraw.Draw(panel)
    center_x, row_center_y = panel_width // 2, FOOTER_HEIGHT // 2
    column_gap = 24
    center_lines = (lyric,) if lyric else ()
    center_size = 37
    center_bold = not (show_points or finger_guide)
    if show_points:
        center_lines = ("藍圈：原始指尖　橘點：補償後", "1 食指　2 中指　3 無名指　4 小指")
        center_size = 25
    elif finger_guide:
        center_lines = tuple("　".join(finger_guide[i:i + 2]) for i in range(0, len(finger_guide), 2))
        center_size = 25
    center_width = 0
    if center_lines:
        center_width = max(text_width(line, center_size, bold=center_bold) for line in center_lines)
        center_space = 2 * (center_x - PANEL_PADDING - column_gap)
        if center_width > center_space:
            center_size = max(1, int(center_size * center_space / center_width))
            center_width = max(text_width(line, center_size, bold=center_bold) for line in center_lines)
        centered_lines(draw, center_x, row_center_y, center_lines, center_size, anchor="mm", bold=center_bold)

    feedback_lines = (feedback,)
    feedback_size = 29
    if feedback:
        available = panel_width - 2 * PANEL_PADDING - column_gap
        feedback_font = font(feedback_size)
        if center_width:
            available = max(1, min(available, int(center_x - center_width / 2) - PANEL_PADDING - column_gap))
            if text_width(feedback, feedback_size, bold=False) > available and len(feedback) > 1:
                half_width = feedback_font.getlength(feedback) / 2
                split = min(range(1, len(feedback)),
                            key=lambda i: abs(feedback_font.getlength(feedback[:i]) - half_width))
                feedback_lines = (feedback[:split].rstrip(), feedback[split:].lstrip())
        natural_width = max(text_width(line, feedback_size, bold=False) for line in feedback_lines)
        if natural_width > available:
            feedback_size = max(1, int(feedback_size * available / natural_width))
    centered_lines(draw, PANEL_PADDING, row_center_y, feedback_lines, feedback_size, bold=False)
    if full_view_button is not None:
        x, y, w, h = full_view_button
        draw.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=8, fill=CARD, outline=SOFT)
        text(draw, x + w // 2, y + h // 2, "查看完整畫面", size=25, anchor="mm", bold=False)
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGBA2BGRA)


def render(frame, chord, practice, feedback, window_size, fullscreen, calibrating=False, *,
           focus_bounds=None, camera_rows=None, full_camera_view=False, show_points=False,
           menu_open=False, selected_preset=None):
    """Return the window image, camera rectangle, source rows and clickable controls."""
    width, height = window_size
    windowed_height = HEADER_TOP_PADDING + HEADER_HEIGHT + VIDEO_HEIGHT + FOOTER_HEIGHT
    if width < 3 or height < 3:
        width, height = WIDTH, windowed_height
    layout_height = FULLSCREEN_LAYOUT_HEIGHT if fullscreen else windowed_height
    scale = min(width / WIDTH, height / layout_height)
    panel_width = max(WIDTH, min(1600, int(width * 0.94 / scale)))
    overlay = fullscreen and not full_camera_view
    full_view_button = None
    if calibrating and overlay:
        button_w, button_h = 216, 48
        full_view_button = (panel_width - PANEL_PADDING - button_w, (FOOTER_HEIGHT - button_h) // 2, button_w, button_h)
    lyric = None
    finger_guide = ()
    shortcuts = COMMON_SHORTCUTS
    status = ""
    if calibrating:
        top = calibration_header(panel_width, feedback)
        feedback = ""
    elif practice is None:
        finger_guide = tuple(f"{FINGER_NAMES[finger]} {string}弦{fret}格"
                             for finger, (string, fret) in CHORDS[chord].items())
        top = header(panel_width, chord, None, None, None, None, "single", "單一和弦", "", menu_open=menu_open)
    else:
        current = practice.step
        following = practice.upcoming
        scope_label = SCOPE_LABELS[practice.scope]
        if practice.complete:
            status = f"{scope_label}完成"
            space_action = f"重練{scope_label}"
        elif practice.mode == "manual":
            space_action = "下一個和弦" if following is not None else f"完成{scope_label}"
        else:
            space_action = "開始／暫停"
            if practice.running_since is None:
                status = "已暫停" if practice.last_beat is not None else "等待開始"
            elif practice.position < 0:
                status = f"預備拍  {5 + floor(practice.position)} / 4"
            else:
                status = "跟拍中"
        shortcuts = f"空白鍵 {space_action}　{COMMON_SHORTCUTS}"
        title = "手動練習" if practice.mode == "manual" else "慢速跟拍"
        top = header(panel_width, chord, following.chord if following else None, current.bar,
                     current.beat if current.beats == 2 else None,
                     practice.half_beat, practice.mode, title, status,
                     practice.rhythm, practice.strum_flash, practice.bpm,
                     practice.scope, practice.bar_count, menu_open=menu_open)
        lyric = practice.current_lyric
        if not lyric and practice.scope == "full_song":
            lyric = current.section_label
        top = top.copy()
        draw_chord_progress(top, practice)

    bottom = footer(panel_width, lyric, feedback, full_view_button,
                    show_points and not calibrating, finger_guide)
    top_pad = round(HEADER_TOP_PADDING * scale)
    top_h = top_pad + max(1, round(top.shape[0] * scale))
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
        cv2.convertScaleAbs(top_band, dst=top_band, alpha=1 - HEADER_OPACITY)
        cv2.convertScaleAbs(bottom_band, dst=bottom_band, alpha=1 - FOOTER_OPACITY)
    hx, hy, hw, hh = place_image(top, top_band[top_pad:])
    header_placement = hx, top_pad + hy, hw, hh
    footer_x, footer_y, footer_w, footer_h = place_image(bottom, bottom_band)
    controls = {}
    if full_view_button is not None:
        controls["full_view"] = map_control(full_view_button, (panel_width, FOOTER_HEIGHT),
                                           (footer_x, height - bottom_h + footer_y, footer_w, footer_h))
    if not calibrating:
        button = map_control(mode_button(panel_width), (panel_width, HEADER_HEIGHT), header_placement)
        controls["mode_menu"] = button
        bx, by, bw, bh = button
        shortcut_panel = shortcut_overlay(shortcuts)
        shortcut_h, shortcut_w = (max(1, round(dim * scale)) for dim in shortcut_panel.shape[:2])
        shortcut_top = top_h + round(16 * scale)
        shortcut_right = bx + bw
        place_image(shortcut_panel,
                    screen[shortcut_top:shortcut_top + shortcut_h, shortcut_right - shortcut_w:shortcut_right])
        if practice is not None:
            buttons = dict(zip(("tempo_down", "tempo_up"), tempo_buttons(panel_width)))
            buttons.update(scope_buttons(panel_width))
            for name, rect in buttons.items():
                controls[name] = map_control(rect, (panel_width, HEADER_HEIGHT), header_placement)
        if menu_open:
            menu = mode_menu(selected_preset)
            menu_h, menu_w = (max(1, round(dim * scale)) for dim in menu.shape[:2])
            left = bx + bw - menu_w
            top_y = by + bh + max(1, round(10 * scale))
            mx, my, mw, mh = place_image(menu, screen[top_y:top_y + menu_h, left:left + menu_w])
            placement = left + mx, top_y + my, mw, mh
            for index, name in enumerate(PRACTICE_PRESETS):
                row = (MENU_PADDING, MENU_PADDING + index * MENU_ROW_HEIGHT,
                       MENU_WIDTH - 2 * MENU_PADDING, MENU_ROW_HEIGHT)
                controls[name] = map_control(row, (MENU_WIDTH, menu.shape[0]), placement)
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
