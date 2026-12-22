"""Windows practice screen. Keep the video and its overlays in camera coordinates."""
from functools import lru_cache
from math import ceil, floor

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw

from chorus import MAX_BPM, MIN_BPM, ORIGINAL_BPM, PRACTICE_PRESETS, TITLE
from fretcoach import CHORDS, FINGER_NAMES, STRINGS, draw_number, fret_distance
from typography import font


WIDTH = 960
HEADER_HEIGHT = 220
CALIBRATION_HEIGHT = 58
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
NEXT_FINGER_MARK = "#FF47AE"

ACTIVE_CARD_FILL = (*ImageColor.getrgb(ACTIVE_CARD), 0x26)
ACCENT_BGR = ImageColor.getrgb(ACCENT)[::-1]
STRUM_GUIDE_BGR = ImageColor.getrgb(STRUM_GUIDE)[::-1]
STRUM_TRAIL_BGR = ImageColor.getrgb(STRUM_TRAIL)[::-1]
NEXT_FINGER_MARK_BGR = ImageColor.getrgb(NEXT_FINGER_MARK)[::-1]

FINGER_NUMBER = {"index": 1, "middle": 2, "ring": 3, "pinky": 4}
CHORD_SHORTCUTS = tuple(zip("123456", ("C", "G", "Am", "Em", "F", "D")))
COMMON_SHORTCUTS = "C 校正　H 按法　M 鏡像　Esc 離開"
CALIBRATION_SHORTCUTS = "C 取消校正　Esc 離開"
SCOPE_LABELS = {"chorus": "副歌", "full_song": "整首"}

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


class PanelDraw:
    """Draw a panel in window pixels using its existing layout coordinates."""

    def __init__(self, layout_size, pixel_size):
        self.image = Image.new("RGBA", pixel_size)
        self.draw = ImageDraw.Draw(self.image)
        self.scale_x = pixel_size[0] / layout_size[0]
        self.scale_y = pixel_size[1] / layout_size[1]

    def _coords(self, coords):
        return tuple(round(coord * (self.scale_y if index % 2 else self.scale_x))
                     for index, coord in enumerate(coords))

    def _length(self, value):
        return max(1, round(value * self.scale_y))

    def text(self, coords, value, *, size, fill, anchor, stroke_width=0):
        self.draw.text(self._coords(coords), value, font=font(self._length(size)), fill=fill, anchor=anchor,
                       stroke_width=self._length(stroke_width) if stroke_width else 0)

    def rounded_rectangle(self, coords, *, radius, width=1, **style):
        self.draw.rounded_rectangle(self._coords(coords), radius=self._length(radius),
                                    width=self._length(width), **style)

    def ellipse(self, coords, **style):
        self.draw.ellipse(self._coords(coords), **style)

    def line(self, coords, *, width, fill):
        self.draw.line(self._coords(coords), width=self._length(width), fill=fill)

    def bgra(self):
        return cv2.cvtColor(np.asarray(self.image), cv2.COLOR_RGBA2BGRA)


def text(draw, x, y, value, size=23, color=INK, anchor="lm", *, bold=True):
    draw.text((x, y), value, size=size, fill=color, anchor=anchor,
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
        if chord == "F" and finger == "index":
            draw.rounded_rectangle((pos-radius, y-radius, pos+spacing+radius, y+radius),
                                   radius=radius, fill=ACCENT if current else SOFT)
            pos += spacing // 2
        else:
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
    width = (min(260, 210 + (panel_width - WIDTH) // 2) if panel_width < 1160
             else min(322, 260 + (panel_width - WIDTH) // 2))
    return panel_width - PANEL_PADDING - width, 8, width, 46


def tempo_buttons(panel_width):
    right = mode_button(panel_width)[0] - 12
    width, button_width = (188, 42) if panel_width < 1160 else (220, 50)
    return (right - width, 8, button_width, 46), (right - button_width, 8, button_width, 46)


def chord_card_widths(panel_width):
    body = panel_width - 2 * PANEL_PADDING - 24
    return round(body * 0.28), round(body * 0.24)


def metronome_button(panel_width):
    left, top, width, height = scope_buttons(panel_width)["full_song"]
    return left + width + 8, top, metronome_width(panel_width), height


def metronome_width(panel_width):
    return 106 if panel_width < 1160 else 124


def draw_mode_button(draw, panel_width, label, expanded):
    x, y, w, h = mode_button(panel_width)
    draw.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=8, fill=CARD,
                           outline=ACCENT if expanded else SOFT)
    cx, cy = x + w - 22, y + h // 2
    available = w - 52
    text(draw, x + 14, cy, label, size=fit_font_size(label, 24, available, bold=False), bold=False)
    offset = -4 if expanded else 4
    draw.line((cx - 7, cy - offset, cx, cy + offset, cx + 7, cy - offset), fill=INK, width=2)


@lru_cache(maxsize=len(PRACTICE_PRESETS) + 1)
def mode_menu(selected, layout_size, pixel_size):
    _, height = layout_size
    draw = PanelDraw(layout_size, pixel_size)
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
    return draw.bgra()


def draw_tempo(draw, panel_width, bpm):
    minus, plus = tempo_buttons(panel_width)
    center = (minus[0] + plus[0] + plus[2]) // 2
    label = f"{bpm} BPM"
    label_space = plus[0] - (minus[0] + minus[2]) - 6
    text(draw, center, 22 if ORIGINAL_BPM is not None else 31, label,
         size=fit_font_size(label, 26, label_space, bold=False),
         anchor="mm", bold=False)
    if ORIGINAL_BPM is not None:
        reference = f"原曲 {ORIGINAL_BPM} BPM"
        text(draw, center, 44, reference, size=fit_font_size(reference, 16, label_space, bold=False),
             color=ACCENT, anchor="mm", bold=False)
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
    tab_width, stride = (72, 80) if panel_width < 1160 else (92, 100)
    tempo_left = tempo_buttons(panel_width)[0][0]
    group_width = stride + tab_width + 8 + metronome_width(panel_width)
    left = min(panel_width // 2 - 112, tempo_left - 12 - group_width)
    _, control_top, _, control_height = mode_button(panel_width)
    tab_height = 34
    top = control_top + (control_height - tab_height) // 2
    return {scope: (left + i * stride, top, tab_width, tab_height) for i, scope in enumerate(SCOPE_LABELS)}


def restart_button(panel_width):
    return panel_width - PANEL_PADDING - 132, 184, 132, 32


def volume_buttons(panel_width):
    left = playback_policy_button(panel_width)[0] - 196
    return (left, 184, 32, 32), (left + 152, 184, 32, 32)


def playback_policy_button(panel_width):
    x, y, _, h = restart_button(panel_width)
    return x - 148, y, 136, h


def draw_scopes(draw, panel_width, selected):
    for scope, (x, y, w, h) in scope_buttons(panel_width).items():
        active = scope == selected
        draw.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=8,
                               fill=ACCENT if active else CARD, outline=None if active else SOFT)
        text(draw, x + w // 2, y + h // 2, SCOPE_LABELS[scope], size=23,
             color=DARK if active else INK, anchor="mm", bold=False)


@lru_cache(maxsize=64)
def header(panel_width, pixel_size, chord, upcoming, bar, split_beat, half_beat, mode, mode_label, status,
           rhythm=(), flash=None, bpm=None, scope=None, bar_count=0, menu_open=False, metronome_enabled=True, playback_policy="tracking", volume=1):
    draw = PanelDraw((panel_width, HEADER_HEIGHT), pixel_size)
    draw_mode_button(draw, panel_width, mode_label, menu_open)
    _, control_top, _, control_height = mode_button(panel_width)
    title_y = control_top + control_height // 2
    title = "FretCoach" if mode == "single" else TITLE
    if status:
        status_size = 20
        status_x = PANEL_PADDING + text_width(title, 34) + 20
        status_y = title_y
        scope_left = scope_buttons(panel_width)["chorus"][0]
        if status_x + text_width(status, status_size, bold=False) + 12 > scope_left:
            status_x = PANEL_PADDING
            status_y += 20
            title_y -= 12
        text(draw, status_x, status_y, status, size=status_size, color=SOFT, bold=False)
    text(draw, PANEL_PADDING, title_y, title, size=34)
    right = panel_width - PANEL_PADDING
    gap = 12
    current_w, next_w = chord_card_widths(panel_width)
    chord_card(draw, PANEL_PADDING, current_w, chord, True)
    next_x = PANEL_PADDING + current_w + gap
    if mode == "single":
        chord_shortcuts(draw, next_x, right, chord)
    else:
        x, y, w, h = restart_button(panel_width)
        draw.rounded_rectangle((x, y, x + w, y + h), radius=7, fill=CARD, outline=SOFT)
        text(draw, x + w // 2, y + h // 2, "重新播放", size=23, anchor="mm", bold=False)
        x, y, w, h = playback_policy_button(panel_width)
        draw.rounded_rectangle((x, y, x + w, y + h), radius=7, fill=CARD, outline=ACCENT)
        text(draw, x + w // 2, y + h // 2, "偵測暫停" if playback_policy == "tracking" else "持續播放",
             size=23, anchor="mm", bold=False)
        minus, plus = volume_buttons(panel_width)
        for (x, y, w, h), label in ((minus, "−"), (plus, "+")):
            draw.rounded_rectangle((x, y, x+w, y+h), radius=7, fill=CARD, outline=SOFT)
            text(draw, x+16, y+16, label, size=24, anchor="mm", bold=False)
        text(draw, minus[0]+92, 200, f"伴奏 {volume}%", size=20, anchor="mm", bold=False)
        draw_scopes(draw, panel_width, scope)
        draw_metronome(draw, panel_width, metronome_enabled)
        draw_tempo(draw, panel_width, bpm)
        chord_card(draw, next_x, next_w, upcoming, False)
        draw_rhythm(draw, next_x + next_w + gap, right, bar, bar_count, split_beat, half_beat, rhythm, flash)
        text(draw, PANEL_PADDING, 204, "換和弦進度" if mode == "slow" else "循環拍數",
             size=22, bold=False)
    return draw.bgra()


def draw_metronome(draw, panel_width, metronome_enabled):
    x, y, w, h = metronome_button(panel_width)
    draw.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=7, fill=CARD, outline=SOFT)
    square_x, square_y = x + 9, y + (h - 16) // 2
    draw.rounded_rectangle((square_x, square_y, square_x + 16, square_y + 16), radius=3,
                           fill=ACCENT if metronome_enabled else CARD, outline=ACCENT if metronome_enabled else SOFT)
    if metronome_enabled:
        draw.line((square_x + 3, square_y + 8, square_x + 7, square_y + 12,
                   square_x + 13, square_y + 4), fill=DARK, width=2)
    text(draw, x + 35, y + h // 2, "節拍聲", size=fit_font_size("節拍聲", 21, w - 43, bold=False), bold=False)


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


def draw_chord_progress(screen, panel_width, practice):
    step = practice.step
    elapsed = practice.chord_elapsed_beats
    active = practice.half_beat is not None
    track = (0, 0, 0, 100)
    pulse = (56, 84, 126, 230)
    fill = (*ACCENT_BGR, 255)
    normal = (*ImageColor.getrgb(INK)[::-1], 255)
    left, gap = PANEL_PADDING + 118, 6
    width = volume_buttons(panel_width)[0][0] - left - 12
    scale_x, scale_y = screen.shape[1] / panel_width, screen.shape[0] / HEADER_HEIGHT
    y0, y1 = round(192 * scale_y), round(216 * scale_y)
    if y1 <= y0:
        return
    for beat in range(step.beats):
        x0 = left + beat * (width + gap) // step.beats
        x1 = left + (beat + 1) * (width + gap) // step.beats - gap
        start, end = round(x0 * scale_x), round(x1 * scale_x)
        if end <= start:
            continue
        current = active and beat == floor(elapsed)
        cv2.rectangle(screen, (start, y0), (end - 1, y1 - 1), pulse if current else track, -1)
        pixels = round((x1 - x0) * max(0.0, min(1.0, elapsed - beat)))
        fill_end = round((x0 + pixels) * scale_x)
        if fill_end > start:
            cv2.rectangle(screen, (start, y0), (fill_end - 1, y1 - 1), fill, -1)
        center = (x0 + x1) // 2
        color = (*DARK[::-1], 255) if x0 + pixels >= center else (fill if current else normal)
        draw_number(screen, step.beat + beat + 1, (round(center * scale_x), round(204 * scale_y)),
                    0.69 * scale_y, color, bold=False, outline=False)


@lru_cache(maxsize=16)
def shortcut_overlay(shortcuts, layout_size, pixel_size):
    width, height = layout_size
    draw = PanelDraw(layout_size, pixel_size)
    size = fit_font_size(shortcuts, 24, width - 48, bold=False)
    x, y = width // 2, height // 2
    draw.text((x + 1, y + 2), shortcuts, size=size, fill=(0, 0, 0, 145), anchor="mm")
    text(draw, x, y, shortcuts, size=size, anchor="mm", bold=False)
    return draw.bgra()


@lru_cache(maxsize=16)
def calibration_header(panel_width, pixel_size, instruction, keys=CALIBRATION_SHORTCUTS):
    draw = PanelDraw((panel_width, CALIBRATION_HEIGHT), pixel_size)
    right = panel_width - PANEL_PADDING
    shortcut_size = 23
    available = right - PANEL_PADDING - text_width(keys, shortcut_size, bold=False) - 24
    text(draw, PANEL_PADDING, 29, instruction, size=fit_font_size(instruction, 30, available, bold=False),
         color=ACCENT, bold=False)
    text(draw, right, 29, keys, size=shortcut_size, anchor="rm", bold=False)
    return draw.bgra()


def centered_lines(draw, x, y, lines, size, color=INK, anchor="lm", *, bold=True):
    spacing = size + 7
    top = y - (len(lines) - 1) * spacing / 2
    for index, line in enumerate(lines):
        text(draw, x, top + index * spacing, line, size=size, color=color, anchor=anchor, bold=bold)


@lru_cache(maxsize=128)
def footer(panel_width, pixel_size, lyric, feedback, show_points, finger_guide, sound_feedback, progress=0):
    draw = PanelDraw((panel_width, FOOTER_HEIGHT), pixel_size)
    center_x, row_center_y = panel_width // 2, FOOTER_HEIGHT // 2
    column_gap = 24
    center_lines = (lyric,) if lyric else ()
    center_size = 37
    if show_points:
        center_lines = ("藍圈：原始指尖　橘點：補償後", "1 食指　2 中指　3 無名指　4 小指")
        center_size = 25
    elif finger_guide:
        center_lines = tuple("　".join(finger_guide[i:i + 2]) for i in range(0, len(finger_guide), 2))
        center_size = 25
    center_width = 0
    if center_lines:
        center_width = max(text_width(line, center_size, bold=False) for line in center_lines)
        center_space = 2 * (center_x - PANEL_PADDING - column_gap)
        if center_width > center_space:
            center_size = max(1, int(center_size * center_space / center_width))
            center_width = max(text_width(line, center_size, bold=False) for line in center_lines)
        if lyric and not show_points and not finger_guide:
            text(draw, center_x, row_center_y, lyric, center_size, "#ffffff", "mm", bold=False)
            if progress:
                mask = PanelDraw((panel_width, FOOTER_HEIGHT), pixel_size)
                text(mask, center_x, row_center_y, lyric, center_size, ACCENT, "mm", bold=False)
                edge = round((center_x + (progress / 100 - .5) * center_width) * draw.scale_x)
                draw.image.paste(mask.image.crop((0, 0, edge, pixel_size[1])), (0, 0))
        else:
            centered_lines(draw, center_x, row_center_y, center_lines, center_size, anchor="mm", bold=False)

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
    if sound_feedback:
        available = max(1, int(center_x - center_width / 2) - PANEL_PADDING - column_gap)
        size = fit_font_size(sound_feedback, 29, available, bold=False)
        text(draw, panel_width - PANEL_PADDING, row_center_y, sound_feedback, size=size, anchor="rm", bold=False)
    return draw.bgra()


REPORT_SIZE = (880, 364)
REPORT_PALETTE = {
    "background": "#F4F3ED",
    "surface": "#FFFFFF",
    "surface_alt": "#F0F1EC",
    "tile_neutral": "#F2F3EF",
    "tile_correct": "#E8F5EE",
    "tile_wrong": "#FCEAEC",
    "border": "#D8DED9",
    "text": "#263238",
    "muted": "#5E6A70",
    "track": "#E1E6E2",
    "correct": "#27815F",
    "wrong": "#D34E5C",
    "unknown": "#687B84",
}
REPORT_COLORS = {key: REPORT_PALETTE[key] for key in ("correct", "wrong", "unknown")}


@lru_cache(maxsize=16)
def practice_report(summary, sound_summary, bpm, pixel_size, unavailable=0):
    draw = PanelDraw(REPORT_SIZE, pixel_size)
    correct, wrong, unjudged, losses, longest = summary
    matched, mismatch, uncertain, missing, total = sound_summary
    ink, muted, rule = "#1D3039", "#526673", "#E2E9EB"
    green, red, amber, grey = "#16846A", "#DD5961", "#E7AE36", "#97A9B6"
    draw.rounded_rectangle((0, 0, 879, 363), radius=22, fill="#FFFFFF", outline=rule)
    draw.rounded_rectangle((34, 23, 40, 51), radius=3, fill=amber)
    text(draw, 54, 37, "練習摘要", 28, ink, bold=False)
    text(draw, 198, 39, TITLE, 18, muted, bold=False)
    draw.rounded_rectangle((718, 18, 846, 56), radius=19, fill="#EDF6F3")
    text(draw, 782, 37, f"{bpm} BPM", 19, "#126B58", "mm", bold=False)
    draw.line((34, 72, 846, 72), width=1, fill=rule)

    def row(y, title, result, entries):
        text(draw, 34, y, title, 21, ink, bold=False)
        text(draw, 846, y, result, 18, muted, "rm", bold=False)
        total_count = sum(count for _, count, _ in entries)
        draw.rounded_rectangle((34, y+23, 846, y+37), radius=7, fill=rule)
        edge = 34
        for i, (label, count, color) in enumerate(entries):
            end = edge + 812 * count / max(1, total_count)
            if count:
                draw.rounded_rectangle((edge, y+23, end, y+37),
                                       radius=min(6, (end-edge)/2), fill=color)
            edge = end
            x = 34 + i * 207
            draw.ellipse((x, y+56, x+10, y+66), fill=color)
            text(draw, x+19, y+61, label, 17, muted, bold=False)
            text(draw, x+171, y+61, str(count), 19, ink, "rm", bold=False)

    segments = correct + wrong + unjudged
    row(99, "和弦指位", f"{correct} / {segments} 段正確",
        (("正確", correct, green), ("按錯", wrong, red), ("未判定", unjudged, grey)))
    row(204, "刷弦聲音", f"{total-missing-unavailable} / {total} 拍有起音",
        (("和弦相符", matched, green), ("和弦不符", mismatch, red),
         ("未確認", uncertain, amber), ("未偵測起音", missing, grey)))
    draw.line((34, 293, 846, 293), width=1, fill=rule)
    text(draw, 34, 328, f"琴頸追蹤中斷 {losses} 次", 17, ink, bold=False)
    text(draw, 242, 328, f"最長 {longest:.2f} 秒" if losses else "最長 —", 17, muted, bold=False)
    text(draw, 846, 328, "未確認的拍點不計為按錯", 16, muted, "rm", bold=False)
    return draw.bgra()


def practice_report_image(title, scope, timestamp, bpm, summary, sound_summary, details):
    width = 1440
    padding = 56
    card_width = width - 2 * padding
    tile_columns = 8
    tile_gap = 8
    tile_height = 72
    tile_width = (card_width - 36 - tile_gap * (tile_columns - 1)) // tile_columns
    groups = {}
    for detail in details:
        groups.setdefault(detail[2], []).append(detail)

    group_heights = []
    for items in groups.values():
        rows = ceil(len(items) / tile_columns)
        group_heights.append(56 + rows * (tile_height + tile_gap) + 12)
    content_top = 190
    summary_height = 292
    height = content_top + sum(group_heights) + max(0, len(group_heights) - 1) * 14
    height += 28 + summary_height + 48
    draw = PanelDraw((width, height), (width, height))
    palette = REPORT_PALETTE
    draw.rounded_rectangle((0, 0, width, height), radius=0, fill=palette["background"])
    draw.rounded_rectangle((0, 0, width, 164), radius=0, fill=palette["surface"])
    text(draw, padding, 55, "練習成果", size=38, color=palette["text"], bold=False)
    text(draw, padding, 111,
         f"{title}　·　{scope}　·　{bpm} BPM　·　共 {len(details)} 段和弦", size=22,
         color=palette["muted"], bold=False)
    text(draw, width - padding, 55, timestamp.strftime("%Y/%m/%d　%H:%M"), size=18,
         color=palette["muted"], anchor="rm", bold=False)
    text(draw, padding, 145, "指位　按對／按錯／未判斷　　聲音　相符／不符／未確認　　— 未偵測",
         size=15, color=palette["muted"], bold=False)

    colors = REPORT_COLORS
    y = content_top
    for chord, items in groups.items():
        rows = ceil(len(items) / tile_columns)
        card_height = 56 + rows * (tile_height + tile_gap) + 12
        draw.rounded_rectangle((padding, y, width - padding, y + card_height), radius=14,
                               fill=palette["surface"], outline=palette["border"], width=1)
        draw.rounded_rectangle((padding, y, padding + 6, y + card_height), radius=3,
                               fill=ACCENT)
        text(draw, padding + 22, y + 30, chord, size=25, color=palette["text"], bold=False)
        text(draw, padding + 96, y + 30, f"{len(items)} 段", size=15, color=palette["muted"], bold=False)
        tile_x = padding + 18
        tile_y = y + 48
        for index, (bar, beat, _, finger_result, sound_results, sound_reasons) in enumerate(items):
            column, row = index % tile_columns, index // tile_columns
            x = tile_x + column * (tile_width + tile_gap)
            top = tile_y + row * (tile_height + tile_gap)
            finger_color = colors["unknown"] if finger_result is None else (
                colors["correct"] if finger_result else colors["wrong"])
            finger_fill = (palette["tile_neutral"] if finger_result is None else
                           palette["tile_correct"] if finger_result else palette["tile_wrong"])
            draw.rounded_rectangle((x, top, x + tile_width, top + tile_height), radius=9,
                                   fill=finger_fill, outline=palette["border"], width=1)
            text(draw, x + 9, top + 15, f"第 {bar} 小節・{beat} 拍", size=12,
                 color=palette["muted"], bold=False)
            finger_label = "指位：未判斷" if finger_result is None else (
                "指位：按對" if finger_result else "指位：按錯")
            text(draw, x + 9, top + 37, finger_label, size=14, color=finger_color, bold=False)
            sound_counts = (sum(value is True for value in sound_results),
                            sum(value is False for value in sound_results),
                            sum(value is None for value in sound_results))
            if sound_results:
                sound_label = f"聲音 相{sound_counts[0]} 不{sound_counts[1]} 未{sound_counts[2]} 無起音{sound_results.count('missing')}"
                sound_color = colors["wrong"] if sound_counts[1] else (
                    colors["unknown"] if sound_counts[2] or "missing" in sound_results else colors["correct"])
                reason = next((value for value in sound_reasons if value), None)
                if reason:
                    short_reason = {
                        "收音音量太低": "音量低",
                        "輸入音量過高或破音": "破音",
                        "音高訊號太弱": "音高弱",
                        "和弦特徵太相近": "和弦相近",
                        "和弦音不完整或雜音干擾": "音不全／雜音",
                        "音訊資料中斷": "收音中斷",
                    }.get(reason, "音不明")
                    sound_label += f"・{short_reason}"
            else:
                sound_label, sound_color = "聲音 —", colors["unknown"]
            sound_size = fit_font_size(sound_label, 11, tile_width - 18, bold=False)
            text(draw, x + 9, top + 58, sound_label, size=sound_size,
                 color=sound_color, bold=False)
        y += card_height + 14

    summary_y = y + 8
    draw.rounded_rectangle((padding, summary_y, width - padding, summary_y + summary_height), radius=16,
                           fill=palette["surface"])
    text(draw, padding + 24, summary_y + 34, "整體摘要", size=25, color=palette["text"], bold=False)
    correct, wrong, unjudged, losses, longest = summary
    audio_correct, audio_wrong, audio_unknown, audio_missing, audio_total = sound_summary
    entries = (
        ("指位判定", (f"按對 {correct}", f"按錯 {wrong}", f"未判斷 {unjudged}"),
         (correct, wrong, unjudged), (colors["correct"], colors["wrong"], colors["unknown"])),
        ("刷弦聲音", (f"相符 {audio_correct}", f"不符 {audio_wrong}", f"未確認 {audio_unknown}・未起音 {audio_missing}"),
         (audio_correct, audio_wrong, audio_unknown, audio_missing), (colors["correct"], colors["wrong"], "#DDA329", colors["unknown"])),
    )
    card_y = summary_y + 56
    metric_width = 408
    metric_gap = 18
    for index, (label, values, counts, bar_colors) in enumerate(entries):
        x = padding + 20 + index * (metric_width + metric_gap)
        draw.rounded_rectangle((x, card_y, x + metric_width, card_y + 151), radius=12,
                               fill=palette["surface_alt"])
        text(draw, x + 16, card_y + 27, label, size=18, color=palette["text"], bold=False)
        text(draw, x + 16, card_y + 58, "　 ·　".join(values), size=13,
             color=palette["text"], bold=False)
        total = sum(counts)
        bar_x, bar_y, bar_width, bar_height = x + 16, card_y + 88, metric_width - 32, 14
        draw.rounded_rectangle((bar_x, bar_y, bar_x + bar_width, bar_y + bar_height), radius=5,
                               fill=palette["track"])
        if total:
            edge = bar_x
            for count, color in zip(counts, bar_colors):
                segment_width = round(bar_width * count / total)
                if segment_width:
                    draw.rounded_rectangle((edge, bar_y, edge + segment_width, bar_y + bar_height),
                                           radius=4, fill=color)
                    edge += segment_width
        text(draw, x + 16, card_y + 126, f"共 {total} 次判定", size=13,
             color=palette["muted"], bold=False)
    tracking_x = padding + 20 + 2 * (metric_width + metric_gap)
    draw.rounded_rectangle((tracking_x, card_y, tracking_x + metric_width, card_y + 151), radius=12,
                           fill=palette["surface_alt"])
    text(draw, tracking_x + 16, card_y + 27, "琴頸追蹤", size=18,
         color=palette["text"], bold=False)
    text(draw, tracking_x + 16, card_y + 73, f"中斷 {losses} 次", size=22,
         color=palette["text"], bold=False)
    text(draw, tracking_x + 16, card_y + 112,
         f"最久 {longest:.2f} 秒" if losses else "最久 —", size=16,
         color=palette["muted"], bold=False)
    note_y = summary_y + summary_height - 18
    text(draw, padding + 24, note_y,
         f"指位依每段最後一次穩定判定。聲音依刷法拍點判定（共 {audio_total} 次）；聲音黃色為未確認，灰色為未偵測起音。",
         size=13, color=palette["muted"], bold=False)
    return draw.bgra()


def render(frame, chord, practice, feedback, window_size, calibrating=False, *, grip_title=None,
           show_points=False, menu_open=False, selected_preset=None, sound_feedback=None, metronome_enabled=True, volume=1):
    """Return the window image, camera rectangle and clickable controls."""
    width, height = window_size
    if width < 3 or height < 3:
        width, height = WIDTH, FULLSCREEN_LAYOUT_HEIGHT
    scale = min(width / WIDTH, height / FULLSCREEN_LAYOUT_HEIGHT)
    panel_width = max(WIDTH, min(1600, int(width * 0.94 / scale)))

    def panel_pixels(layout_width, layout_height):
        return max(1, round(layout_width * scale)), max(1, round(layout_height * scale))

    top_layout_height = CALIBRATION_HEIGHT if calibrating else HEADER_HEIGHT
    top_pixels = panel_pixels(panel_width, top_layout_height)
    progress = 0
    lyric = None
    finger_guide = ()
    shortcuts = COMMON_SHORTCUTS
    status = ""
    if grip_title:
        top = calibration_header(panel_width, top_pixels, grip_title, "空白鍵 採用　S 跳過　H 取消")
        lyric = chord
    elif calibrating:
        top = calibration_header(panel_width, top_pixels, feedback)
        feedback = ""
    elif practice is None:
        finger_guide = tuple("食指 1、2弦1格" if chord == "F" and finger == "index" else f"{FINGER_NAMES[finger]} {string}弦{fret}格"
                             for finger, (string, fret) in CHORDS[chord].items())
        top = header(panel_width, top_pixels, chord, None, None, None, None, "single",
                     f"單獨練 {chord}", "", menu_open=menu_open)
    else:
        current = practice.step
        following = practice.upcoming
        scope_label = SCOPE_LABELS[practice.scope]
        if practice.complete:
            status = f"{scope_label}完成"
            space_action = f"重練{scope_label}"
        elif practice.mode == "manual":
            if practice.manual_pause_since is not None:
                status = "等待指板"
            space_action = "下一個和弦" if following is not None else f"完成{scope_label}"
        else:
            space_action = "開始／暫停"
            if practice.running_since is None:
                status = "已暫停" if practice.last_beat is not None else "等待開始"
            elif practice.position < 0:
                status = f"預備拍  {5 + floor(practice.position)} / 4"
            else:
                status = "跟拍中"
        shortcuts = f"T 播放模式　R 重新播放　空白鍵 {space_action}　{COMMON_SHORTCUTS}"
        preset = PRACTICE_PRESETS.get(selected_preset)
        mode_label = preset.label if preset else ("手動練習" if practice.mode == "manual" else "慢速跟拍")
        top = header(panel_width, top_pixels, chord, following.chord if following else None, current.bar,
                     current.beat if current.beats == 2 else None,
                     practice.half_beat, practice.mode, mode_label, status,
                     practice.rhythm, practice.strum_flash, practice.bpm,
                     practice.scope, practice.bar_count, menu_open=menu_open, metronome_enabled=metronome_enabled,
                     playback_policy=practice.playback_policy, volume=volume)
        lyric, progress = practice.karaoke
        if not lyric and practice.scope == "full_song":
            lyric = current.section_label
            progress = 0
        top = top.copy()
        draw_chord_progress(top, panel_width, practice)

    bottom = footer(panel_width, panel_pixels(panel_width, FOOTER_HEIGHT), lyric, feedback,
                    show_points and not calibrating, finger_guide, sound_feedback, round(progress * 100))
    top_pad = round(HEADER_TOP_PADDING * scale)
    top_h = top_pad + top.shape[0]
    bottom_h = bottom.shape[0]
    screen = np.zeros((height, width, 3), dtype=np.uint8)
    camera_rect = place_image(frame, screen)
    top_band, bottom_band = screen[:top_h], screen[-bottom_h:]
    cv2.convertScaleAbs(top_band, dst=top_band, alpha=1 - HEADER_OPACITY)
    cv2.convertScaleAbs(bottom_band, dst=bottom_band, alpha=1 - FOOTER_OPACITY)
    hx, hy, hw, hh = place_image(top, top_band[top_pad:])
    header_placement = hx, top_pad + hy, hw, hh
    place_image(bottom, bottom_band)
    controls = {}
    if not calibrating:
        button = map_control(mode_button(panel_width), (panel_width, HEADER_HEIGHT), header_placement)
        controls["mode_menu"] = button
        bx, by, bw, bh = button
        shortcut_layout = min(panel_width - PANEL_PADDING, max(560, text_width(shortcuts, 24, bold=False) + 48)), 60
        shortcut_w, shortcut_h = panel_pixels(*shortcut_layout)
        shortcut_panel = shortcut_overlay(shortcuts, shortcut_layout, (shortcut_w, shortcut_h))
        shortcut_top = top_h + round(16 * scale)
        shortcut_right = bx + bw
        place_image(shortcut_panel,
                    screen[shortcut_top:shortcut_top + shortcut_h, shortcut_right - shortcut_w:shortcut_right])
        if practice is not None:
            buttons = dict(zip(("tempo_down", "tempo_up"), tempo_buttons(panel_width)))
            buttons.update(scope_buttons(panel_width))
            buttons["toggle_metronome"] = metronome_button(panel_width)
            buttons["volume_down"], buttons["volume_up"] = volume_buttons(panel_width)
            buttons["restart"] = restart_button(panel_width)
            buttons["playback_policy"] = playback_policy_button(panel_width)
            for name, rect in buttons.items():
                controls[name] = map_control(rect, (panel_width, HEADER_HEIGHT), header_placement)
            if practice.complete:
                report = practice_report(
                    practice.report, practice.sound_report, practice.report_bpm or practice.bpm,
                    panel_pixels(*(2 * v for v in REPORT_SIZE)),
                    sum(reason in ("麥克風未開啟", "音訊資料中斷")
                        for reasons in practice.sound_reasons.values() for reason in reasons),
                )
                place_image(report, screen[top_h + shortcut_h + round(24 * scale):-bottom_h])
        if menu_open:
            menu_layout = MENU_WIDTH, 2 * MENU_PADDING + MENU_ROW_HEIGHT * len(PRACTICE_PRESETS)
            menu_w, menu_h = panel_pixels(*menu_layout)
            menu = mode_menu(selected_preset, menu_layout, (menu_w, menu_h))
            left = bx + bw - menu_w
            top_y = by + bh + max(1, round(10 * scale))
            mx, my, mw, mh = place_image(menu, screen[top_y:top_y + menu_h, left:left + menu_w])
            placement = left + mx, top_y + my, mw, mh
            for index, name in enumerate(PRACTICE_PRESETS):
                row = (MENU_PADDING, MENU_PADDING + index * MENU_ROW_HEIGHT,
                       MENU_WIDTH - 2 * MENU_PADDING, MENU_ROW_HEIGHT)
                controls[name] = map_control(row, menu_layout, placement)
    return screen, camera_rect, controls


def map_control(rect, source_size, placement):
    x, y, w, h = rect
    src_w, src_h = source_size
    left, top, dst_w, dst_h = placement
    x0, x1 = (round(edge * dst_w / src_w) for edge in (x, x + w))
    y0, y1 = (round(edge * dst_h / src_h) for edge in (y, y + h))
    return left + x0, top + y0, x1 - x0, y1 - y0


def place_image(image, destination):
    """Center an image at its native aspect ratio and return its occupied rectangle."""
    height, width = destination.shape[:2]
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    scaled_w, scaled_h = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (width - scaled_w) // 2, (height - scaled_h) // 2
    region = destination[y:y + scaled_h, x:x + scaled_w]
    resized = image if (w, h) == (scaled_w, scaled_h) else cv2.resize(image, (scaled_w, scaled_h))
    if resized.shape[2] == 4:
        alpha = resized[:, :, 3].astype(np.float32) / 255
        cv2.blendLinear(resized[:, :, :3], region, alpha, 1 - alpha, dst=region)
    else:
        region[:] = resized
    return x, y, scaled_w, scaled_h
