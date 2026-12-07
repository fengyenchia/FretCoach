"""Verify a tracked fretboard pose against visible strings and fret wires."""
from dataclasses import replace

import cv2
import numpy as np

from fretcoach import fret_distance


CONFIRM_FRAMES = 3


class LineSamples:
    def __init__(self, centers, offsets, axis, flank, minimum_lines, agreement, anchors=()):
        # Each candidate samples a line and two parallel flanks in fretboard millimetres.
        self.offsets = offsets
        self.centers = centers
        self.minimum_lines = minimum_lines
        self.agreement = agreement
        self.anchors = set(anchors)
        shifts = np.zeros((len(offsets), 3, 2), dtype=np.float32)
        shifts[:, :, axis] = offsets[:, None] + np.array([-flank, 0, flank], dtype=np.float32)
        points = centers[:, None, None, :, :] + shifts[None, :, :, None, :]
        self.shape = points.shape[:-1]
        self.points = points.reshape(-1, 2)

    def find_offsets(self, gray, occlusion, board, *, weak_anchors=False):
        image_points = board.to_image(self.points).reshape(-1, self.shape[-1], 2)
        x, y = (np.ascontiguousarray(image_points[..., axis]) for axis in (0, 1))
        height, width = gray.shape
        visible = (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)
        if occlusion is not None:
            covered = cv2.remap(occlusion, x, y, cv2.INTER_NEAREST, borderValue=255)
            visible &= covered == 0
        valid = visible.reshape(self.shape).all(axis=2)
        samples = cv2.remap(gray, x, y, cv2.INTER_LINEAR).reshape(self.shape).astype(np.float32)
        left, center, right = (samples[:, :, index] for index in range(3))
        # A bright or dark ridge needs contrast on both sides. A single shadow edge
        # is not enough evidence for the center of a string or fret wire.
        bright = np.clip(np.minimum(center - left, center - right), 0, 32)
        dark = np.clip(np.minimum(left - center, right - center), 0, 32)
        counts = valid.sum(axis=-1)
        enough_samples = counts >= max(6, self.shape[-1] * 0.30)
        denominator = np.maximum(1, counts)
        bright_score = (bright * valid).sum(axis=-1) / denominator
        dark_score = (dark * valid).sum(axis=-1) / denominator
        scores = np.maximum(bright_score, dark_score)
        scores[~enough_samples] = 0

        found = {}
        for line, score in enumerate(scores):
            peak = int(score.argmax())
            weak = weak_anchors and line in self.anchors
            minimum, prominence = (1.6, 0.9) if weak else (2.8, 1.3)
            if peak in (0, len(self.offsets) - 1) or score[peak] < max(minimum, np.median(score) + prominence):
                continue
            ridge = bright if bright_score[line, peak] >= dark_score[line, peak] else dark
            strength = ridge[line, peak]
            support = valid[line, peak] & (strength >= (2.5 if weak else 4))
            if support.sum() < max(4, counts[line, peak] * (0.22 if weak else 0.30)):
                continue
            found[line] = self.offsets[peak]
        return found

    def measure(self, gray, occlusion, board, *, max_spacing_error=0.0, weak_anchors=False,
                anchor_samples=None):
        found = self.find_offsets(gray, occlusion, board, weak_anchors=weak_anchors)
        missing = self.anchors - found.keys()
        if anchor_samples is not None and len(found) == self.shape[0] - 1 and len(missing) == 1:
            # An outer string can blend into the fretboard near the nut while
            # remaining visible farther down. Still require evidence for that string.
            line = next(iter(missing))
            recovered = anchor_samples.find_offsets(gray, occlusion, board, weak_anchors=weak_anchors)
            if line in recovered:
                found[line] = recovered[line]
        if not found:
            return None
        observed = np.array(list(found.values()))
        groups = np.abs(observed[:, None] - observed) <= self.agreement
        group = groups[groups.sum(axis=1).argmax()]
        inliers = {line for line, accepted in zip(found, group) if accepted}
        if (len(inliers) < self.minimum_lines or len(inliers) * 2 <= len(observed)
                or not self.anchors.issubset(inliers)):
            # A fresh whole-frame proposal needs broader evidence before allowing a width mismatch.
            if max_spacing_error and (not weak_anchors or len(found) >= 5):
                return self.measure_with_spacing_error(found, max_spacing_error)
            return None
        return float(np.median(observed[group]))

    def measure_with_spacing_error(self, found, max_spacing_error):
        # A small width error can shift the bass and treble strings in opposite directions.
        # Keep both outside strings as anchors so we do not relabel adjacent strings.
        if len(found) < self.minimum_lines or not self.anchors.issubset(found):
            return None
        first, last = min(self.anchors), max(self.anchors)
        spacing_error = (found[last] - found[first]) / (last - first)
        if abs(spacing_error) > max_spacing_error:
            return None
        midpoint = (first + last) / 2
        center_offset = (found[first] + found[last]) / 2
        centered = np.array([offset - spacing_error * (line - midpoint) for line, offset in found.items()])
        inliers = centered[np.abs(centered - center_offset) <= self.agreement]
        if len(inliers) < self.minimum_lines or len(inliers) * 2 <= len(found):
            return None
        return float(np.median(inliers))

    def measure_partly_covered(self, gray, occlusion, board):
        found = self.find_offsets(gray, occlusion, board)
        if len(found) < 4:
            return None
        observed = np.array(list(found.values()))
        agreed = np.abs(observed[:, None] - observed) <= self.agreement
        group = agreed[agreed.sum(axis=1).argmax()]
        inliers = {line for line, accepted in zip(found, group) if accepted}
        missing = self.anchors - inliers
        if len(inliers) < 4 or len(missing) != 1:
            return None
        # A missing outside string is acceptable only when the hand actually
        # covers its expected path. An unexplained missing line can be a string shift.
        points = board.to_image(self.centers[next(iter(missing))])
        height, width = gray.shape
        inside = (points >= 0).all(axis=1) & (points < (width, height)).all(axis=1)
        x, y = points[inside].astype(int).T
        if np.count_nonzero(occlusion[y, x]) < len(points) / 2:
            return None
        return float(np.median(observed[group]))


class ConfirmedOffset:
    def __init__(self, tolerance, deadband):
        self.tolerance = tolerance
        self.deadband = deadband
        self.reset()

    def reset(self):
        self.pending = []
        self.value = 0.0

    def update(self, measured):
        if measured is None or any(abs(measured - prior) > self.tolerance for prior in self.pending):
            self.pending.clear()
        if measured is not None:
            self.pending.append(measured)
        if len(self.pending) == CONFIRM_FRAMES:
            self.confirm(float(np.median(self.pending)))
            self.pending.clear()

    def confirm(self, verified):
        if abs(verified) < self.deadband:
            self.value = 0.0
        elif abs(verified - self.value) >= self.deadband:
            self.value = verified


class FretboardAlignment:
    def __init__(self, board):
        self.frets, self.strings = self.line_samples(board, 0, board.far_fret)
        # The fretting hand can hide the first few frets and both outer strings.
        self.far_frets, self.far_strings = self.line_samples(board, board.far_fret - 1, board.far_fret + 3)
        end_wires = fret_distance(np.arange(max(0, board.far_fret - 2), board.far_fret + 1), board.scale_mm)
        self.anchor_samples = self.string_samples(board, end_wires)
        self.recovery_spacing_error = board.span_nut_mm / 5 * 0.075
        self.along = ConfirmedOffset(tolerance=1.0, deadband=0.5)
        self.across = ConfirmedOffset(tolerance=0.65, deadband=0.30)

    @staticmethod
    def line_samples(board, first, last):
        wires = fret_distance(np.arange(first, last + 1), board.scale_mm).astype(np.float32)
        fret_u = np.broadcast_to(wires[1:, None], (last - first, 25))
        fret_v = board.string_v(6, fret_u) + board.span(fret_u) * np.linspace(0.12, 0.88, 25)
        frets = LineSamples(np.stack((fret_u, fret_v), axis=-1), np.arange(-8, 8.5, 0.5),
                            axis=0, flank=1.5, minimum_lines=2, agreement=0.8)
        return frets, FretboardAlignment.string_samples(board, wires)

    @staticmethod
    def string_samples(board, wires):
        # Stay away from the fret wires when measuring contrast across strings.
        string_u = (wires[:-1, None] + np.diff(wires)[:, None] * np.linspace(0.22, 0.78, 12)).ravel()
        string_u = np.broadcast_to(string_u, (6, string_u.size))
        string_v = board.string_v(np.arange(6, 0, -1)[:, None], string_u)
        # Both outer strings must agree with the interior evidence to reject one-string shifts.
        limit = board.span_nut_mm / 5 * 0.44
        return LineSamples(np.stack((string_u, string_v), axis=-1), np.linspace(-limit, limit, 19),
                           axis=1, flank=1.25, minimum_lines=3, agreement=0.50, anchors=(0, 5))

    def reset(self):
        self.along.reset()
        self.across.reset()

    def measure(self, gray, occlusion, board, *, recovering=False, visible_nut=False, partly_covered=False):
        du = self.frets.measure(gray, occlusion, board)
        spacing_error = self.recovery_spacing_error if recovering else 0.0
        dv = self.strings.measure(gray, occlusion, board, max_spacing_error=spacing_error, weak_anchors=visible_nut,
                                  anchor_samples=self.anchor_samples if visible_nut else None)
        if dv is None and partly_covered:
            dv = self.strings.measure_partly_covered(gray, occlusion, board)
        if recovering and not visible_nut and occlusion is not None and (du is None or dv is None):
            far_du = self.far_frets.measure(gray, occlusion, board)
            far_dv = self.far_strings.measure(gray, occlusion, board, max_spacing_error=spacing_error)
            if far_dv is None and partly_covered:
                far_dv = self.far_strings.measure_partly_covered(gray, occlusion, board)
            if (far_du is not None and far_dv is not None
                    and (du is None or abs(du - far_du) <= self.along.tolerance)
                    and (dv is None or abs(dv - far_dv) <= self.across.tolerance)):
                return far_du, far_dv
        return du, dv

    def refine(self, gray, occlusion, board):
        du, dv = self.measure(gray, occlusion, board)
        self.along.update(du)
        self.across.update(dv)
        return self.correct(board)

    def correct(self, board):
        du, dv = self.along.value, self.across.value
        if du == 0.0 and dv == 0.0:
            return board
        corners = board.to_world(list(board.corners.values())) + np.float32([du, dv])
        return replace(board, corners=dict(zip(board.corners, board.to_image(corners))))
