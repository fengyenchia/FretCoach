"""Find the calibrated guitar grid in a new frame using its visible geometry."""

from dataclasses import replace
from itertools import chain

import cv2
import numpy as np

from fretboard_alignment import FretboardAlignment
from fretcoach import fret_distance


MIN_NUT_CONTRAST = 17.0
NEAR_ANGLES = (0, -6, 6, -12, 12)
NEAR_ZOOMS = (1.0, 0.90, 1.10)
WIDE_ANGLES = NEAR_ANGLES + (-18, 18, -24, 24, -30, 30, -36, 36, -42, 42)
WIDE_ZOOMS = NEAR_ZOOMS + (0.80, 1.22, 0.71, 1.39)


def search_geometry(board):
    """Return the projected nut, fret wires and strings."""
    frets = fret_distance(np.arange(board.far_fret + 1), board.scale_mm)
    across = np.stack((board.string_v(6, frets), board.string_v(1, frets)), axis=1)
    wires = np.stack((np.broadcast_to(frets[:, None], across.shape), across), axis=-1)
    ends = np.array([frets[0], frets[-1]])
    strings = np.stack([
        np.column_stack((ends, board.string_v(string, ends))) for string in range(6, 0, -1)
    ])
    return board.to_image(wires).reshape(-1, 2, 2), board.to_image(strings).reshape(-1, 2, 2)


def line_kernel(lines, size):
    result = np.zeros(size, dtype=np.float32)
    for line in lines:
        cv2.line(result, *np.rint(line).astype(np.int32), 1.0, 1)
    return result / max(float(result.sum()), 1.0)


def directional_edges(dx, dy, vector, sigma=1.5):
    vector = np.float32(vector / np.linalg.norm(vector))
    across = np.abs(dx * vector[1] - dy * vector[0])
    along = np.abs(dx * vector[0] + dy * vector[1])
    contrast = np.clip(across - along, 0, 100)
    return cv2.GaussianBlur(contrast, (0, 0), sigma)


def nut_contrast(image, along, width):
    unit = along / np.linalg.norm(along)
    def shifted(distance):
        dx, dy = unit * distance
        return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), image.shape[::-1],
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    inside_a, inside_b = shifted(-width * 0.28), shifted(width * 0.28)
    outside_a, outside_b = shifted(-width * 0.9), shifted(width * 0.9)
    bright = np.minimum(inside_a, inside_b) - np.maximum(outside_a, outside_b)
    dark = np.minimum(outside_a, outside_b) - np.maximum(inside_a, inside_b)
    return cv2.GaussianBlur(np.clip(np.maximum(bright, dark), 0, 68), (0, 0), 1.4)


def nearby_peaks(projected, nut_line, wires, strings, fret_edges, string_edges, nut_map):
    bounds = np.concatenate((projected, nut_line))
    left = np.floor(bounds.min(axis=0)).astype(int) - 1
    right = np.ceil(bounds.max(axis=0)).astype(int) + 2
    width, height = right - left
    if width > nut_map.shape[1] or height > nut_map.shape[0]:
        return []
    size = height, width
    frets = cv2.matchTemplate(fret_edges, line_kernel(wires - left, size), cv2.TM_CCORR)
    strings_score = cv2.matchTemplate(string_edges, line_kernel(strings - left, size), cv2.TM_CCORR)
    nuts = cv2.matchTemplate(nut_map, line_kernel((nut_line - left)[None], size), cv2.TM_CCORR)
    scores = np.minimum(frets, strings_score) + 0.3 * (frets + strings_score) + nuts * 1.15
    peaks = []
    for _ in range(3):
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score < 12:
            break
        peaks.append((score, projected - left + (x, y)))
        length = np.linalg.norm(projected[2:].mean(axis=0) - projected[:2].mean(axis=0))
        cv2.circle(scores, (x, y), max(8, round(length * 0.16)), 0, -1)
    return peaks


def coarse_positions(gray, occlusion, board, *, wide):
    # The four calibration clicks supply shape and string order. All appearance
    # comes from this frame, which is searched without a location window.
    scale = min(1.0, 384 / max(gray.shape))
    image = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    dx = cv2.Sobel(image, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(image, cv2.CV_32F, 0, 1)
    masked = None
    if occlusion is not None:
        masked = cv2.resize(occlusion, image.shape[::-1], interpolation=cv2.INTER_NEAREST) != 0
        dx[masked] = dy[masked] = 0.0
    if np.count_nonzero((np.abs(dx) + np.abs(dy)) > 28) < 300:
        return []
    wires, strings = search_geometry(board)
    origin = wires[0].mean(axis=0)
    wires = (wires - origin) * scale
    strings = (strings - origin) * scale
    u = -3.0
    nut = board.to_image([[u, board.string_v(6, u)], [u, board.string_v(1, u)]])
    nut = (nut - origin) * scale
    corners = wires[[0, -1]].reshape(4, 2)
    positions = []
    angles = WIDE_ANGLES if wide else NEAR_ANGLES
    zooms = WIDE_ZOOMS if wide else NEAR_ZOOMS
    for degrees in angles:
        rotation = cv2.getRotationMatrix2D((0, 0), degrees, 1.0)[:, :2]
        oriented_wires = wires @ rotation.T
        oriented_strings = strings @ rotation.T
        oriented_nut = nut @ rotation.T
        across = np.mean(oriented_wires[:, 1] - oriented_wires[:, 0], axis=0)
        along = np.mean(oriented_strings[:, 1] - oriented_strings[:, 0], axis=0)
        fret_edges = directional_edges(dx, dy, across)
        string_edges = directional_edges(dx, dy, along)
        pitch = np.linalg.norm(oriented_wires[1].mean(axis=0) - oriented_wires[0].mean(axis=0))
        nut_maps = {}
        for zoom in zooms:
            if wide and degrees in NEAR_ANGLES and zoom in NEAR_ZOOMS:
                continue
            projected = corners @ rotation.T * zoom
            nut_line = oriented_nut * zoom
            nut_width = max(2, round(zoom * pitch * 0.18))
            if nut_width not in nut_maps:
                nut_map = nut_contrast(image, along, nut_width)
                if masked is not None:
                    nut_map[masked] = 0
                nut_maps[nut_width] = nut_map
            if not wide:
                near = nearby_peaks(projected, nut_line, oriented_wires[1:] * zoom, oriented_strings * zoom,
                                    fret_edges, string_edges, nut_maps[nut_width])
                positions.extend((score, np.float32(points / scale)) for score, points in near)
                continue
            left = np.floor(nut_line.min(axis=0)).astype(int) - 1
            right = np.ceil(nut_line.max(axis=0)).astype(int) + 2
            # Correlate the short nut first. Only inspect the larger grid at
            # the most promising positions of that nut.
            width, height = right - left
            lowest = np.maximum(0, np.ceil(left - projected.min(axis=0)).astype(int))
            highest = np.array(image.shape[::-1]) - np.maximum(
                right - left, np.ceil(projected.max(axis=0) - left).astype(int) + 1)
            if np.any(highest < lowest):
                continue
            nut_kernel = line_kernel((nut_line - left)[None], (height, width))
            response = cv2.matchTemplate(nut_maps[nut_width], nut_kernel, cv2.TM_CCORR)
            x0, y0 = lowest
            x1, y1 = highest
            response = response[y0:y1 + 1, x0:x1 + 1].copy()
            peaks, offsets = [], []
            for _ in range(16):
                _, strength, _, (x, y) = cv2.minMaxLoc(response)
                if strength < 4:
                    break
                peaks.append(strength)
                offsets.append(np.array([x + x0, y + y0]) - left)
                cv2.circle(response, (x, y), max(5, round(width * 0.45)), 0, -1)
            if not offsets:
                continue
            offsets = np.float32(offsets)
            frets = sample(fret_edges, sample_lines(oriented_wires[1:] * zoom, 14, 0.05)[None]
                           + offsets[:, None, None]).mean(axis=(1, 2))
            strings_score = sample(string_edges, sample_lines(oriented_strings * zoom, 33, 0.05)[None]
                                   + offsets[:, None, None]).mean(axis=(1, 2))
            scores = np.minimum(frets, strings_score) + 0.3 * (frets + strings_score) + np.array(peaks) * 1.15
            for index in np.argsort(scores)[-3:]:
                positions.append((scores[index], np.float32((projected + offsets[index]) / scale)))
    return [corners for _, corners in sorted(positions, key=lambda item: -item[0])]


def sample_lines(lines, count, margin):
    fraction = np.linspace(margin, 1 - margin, count, dtype=np.float32)
    return lines[:, :1] + (lines[:, 1:] - lines[:, :1]) * fraction[None, :, None]


def sample(image, points):
    shape = points.shape[:-1]
    points = points.reshape(len(points), -1, 2)
    x, y = (np.ascontiguousarray(points[..., i], dtype=np.float32) for i in (0, 1))
    return cv2.remap(image, x, y, cv2.INTER_LINEAR).reshape(shape)


class GeometrySearch:
    def __init__(self, board):
        self.board = board
        wires, strings = search_geometry(board)
        self.reference = wires[[0, -1]].reshape(4, 2)
        self.wires = sample_lines(wires, 18, 0.09)
        self.strings = sample_lines(strings, 40, 0.04)
        string_world = board.to_world(self.strings).reshape(self.strings.shape)
        flanks = string_world[:, None] + np.float32([[0, -1.5], [0, 1.5]])[None, :, None]
        self.flanks = board.to_image(flanks).reshape(flanks.shape)
        nut_v = np.linspace(0.12, 0.88, 16) * board.span_nut_mm
        # The calibration point sits at the fretboard edge of the nut. A wider
        # nut extends farther toward the headstock but shares that same edge.
        nut_u = np.array([[-10, -6, -4, -2, 3, 6], [-15, -11, -6, -2, 3, 6], [-19, -14, -8, -2, 3, 6]])
        u, v = np.broadcast_arrays(nut_u[:, :, None], nut_v)
        self.nut = board.to_image(np.stack((u, v), axis=-1)).reshape(*u.shape, 2)
        prior = -float(fret_distance(1, board.scale_mm)) * 2 ** (1 / 12)
        nut_offsets = prior + np.arange(-8, 9, 2)
        prior_nut_u = u[None] + nut_offsets[:, None, None, None]
        self.prior_nut = board.to_image(np.stack((prior_nut_u, np.broadcast_to(v, prior_nut_u.shape)), axis=-1))
        self.prior_nut = self.prior_nut.reshape(*prior_nut_u.shape, 2)
        positions = prior + np.arange(-10, 10.1, 1)
        u, v = np.broadcast_arrays(positions[:, None, None] + np.array([-1.7, 0, 1.7])[None, :, None],
                                   nut_v[None, None])
        self.prior_wire = board.to_image(np.stack((u, v), axis=-1)).reshape(*u.shape, 2)
        self.samples = np.concatenate([
            self.wires.reshape(-1, 2), self.strings.reshape(-1, 2),
            self.nut[0].reshape(-1, 2), self.flanks.reshape(-1, 2),
        ])
        self.fret_offsets = np.arange(-9, 9.1, 0.75)
        frets_u = fret_distance(np.arange(1, board.far_fret + 1), board.scale_mm)
        width_fractions = np.array([0.18, 0.40, 0.60, 0.82])
        v = board.string_v(6, frets_u[:, None, None]) + board.span(frets_u[:, None, None]) * (
            width_fractions[:, None] + np.linspace(-0.09, 0.09, 9))
        u, v = np.broadcast_arrays(
            frets_u[:, None, None, None, None] + self.fret_offsets[None, None, :, None, None]
            + np.array([-1.5, 0, 1.5])[None, None, None, :, None], v[:, :, None, None])
        self.fret_samples = board.to_image(np.stack((u, v), axis=-1)).reshape(*u.shape, 2)
        fraction, cross = np.broadcast_arrays(frets_u[:, None] / frets_u[-1], 2 * width_fractions - 1)
        self.fret_fit = np.stack((fraction, fraction * cross), axis=-1)

    def local_candidates(self, gray, occlusion):
        nearby = self.nearby_nut_guesses(gray, occlusion, self.reference)
        for guess in chain((self.reference,), nearby):
            corners = self.align_frets(gray, occlusion, guess)
            if (corners is not None
                    and np.max(np.linalg.norm(corners - guess, axis=1)) <= 6
                    and self.nut_strength(gray, occlusion, corners) >= MIN_NUT_CONTRAST
                    and not self.fret_before_nut(gray, occlusion, corners)):
                yield corners

    def candidates(self, gray, occlusion):
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        if occlusion is not None:
            dx[occlusion != 0] = dy[occlusion != 0] = 0
        tried = []
        for wide, limit in ((False, 4), (True, 14)):
            positions = coarse_positions(gray, occlusion, self.board, wide=wide)
            for corners in positions[:limit]:
                if any(np.max(np.linalg.norm(corners - prior, axis=1)) < 9 for prior in tried):
                    continue
                tried.append(corners)
                adjusted = self.refine_candidates(gray, dx, dy, corners, occlusion)
                for _, strength, pose in sorted(adjusted, key=lambda result: -result[0]):
                    if strength < MIN_NUT_CONTRAST:
                        strength = self.nut_strength(gray, occlusion, pose)
                    if strength >= MIN_NUT_CONTRAST and not self.fret_before_nut(gray, occlusion, pose):
                        aligned = self.align_frets(gray, occlusion, pose)
                        if aligned is not None:
                            yield aligned

    def nut_strength(self, gray, occlusion, corners):
        matrix = cv2.getPerspectiveTransform(self.reference, corners)
        nut = cv2.perspectiveTransform(self.nut.reshape(1, -1, 2), matrix)
        return self.nut_response(gray, occlusion, nut.reshape(1, *self.nut.shape))[0]

    def nearby_nut_guesses(self, gray, occlusion, corners):
        """Translate an asynchronous search result to nearby visible nuts in the current frame."""
        matrix = cv2.getPerspectiveTransform(self.reference, corners)
        nut = cv2.perspectiveTransform(self.nut.reshape(1, -1, 2), matrix).reshape(self.nut.shape)
        axis = np.arange(-24, 25, 3, dtype=np.float32)
        shifts = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        strengths = self.nut_response(gray, occlusion, nut + shifts[:, None, None, None, :])
        distance = np.linalg.norm(shifts, axis=1)
        visible = (strengths >= MIN_NUT_CONTRAST) & (distance > 0)
        if not np.any(visible):
            return
        shifts, strengths, distance = shifts[visible], strengths[visible], distance[visible]
        # The nut is bright across its whole width. Rank shifts by how well
        # they also line up the actual string ridges, particularly across the neck.
        strings = cv2.perspectiveTransform(self.strings.reshape(1, -1, 2), matrix)[0]
        flanks = cv2.perspectiveTransform(self.flanks.reshape(1, -1, 2), matrix)[0].reshape(self.flanks.shape)
        center = sample(gray, strings + shifts[:, None, :]).reshape(-1, *self.strings.shape[:-1]).astype(np.float32)
        side_points = flanks + shifts[:, None, None, None, :]
        sides = sample(gray, side_points).astype(np.float32)
        contrast = np.maximum((center[:, :, None] - sides).min(axis=2), (sides - center[:, :, None]).min(axis=2))
        if occlusion is not None:
            contrast[sample(occlusion, strings + shifts[:, None, :]).reshape(contrast.shape) != 0] = 0
        score = np.clip(contrast, 0, 32).mean(axis=(1, 2))
        scores = score + 0.10 * strengths - 0.03 * distance
        for _ in range(4):
            best = int(scores.argmax())
            if not np.isfinite(scores[best]):
                break
            yield corners + shifts[best]
            scores[np.linalg.norm(shifts - shifts[best], axis=1) < 6] = -np.inf

    @staticmethod
    def nut_response(gray, occlusion, nut):
        brightness = sample(gray, nut).astype(np.float32)
        before, after = brightness[:, :, :2], brightness[:, :, 4:]
        inside = brightness[:, :, 2:4]
        # A nut has a wider band of same-polarity contrast than a fret wire.
        bright = np.minimum(inside[:, :, 0] - before.max(axis=2), inside[:, :, 1] - after.max(axis=2))
        dark = np.minimum(before.min(axis=2) - inside[:, :, 0], after.min(axis=2) - inside[:, :, 1])
        strength = np.maximum(bright, dark)
        valid = ((nut >= 1) & (nut < np.array(gray.shape[::-1]) - 1)).all(axis=-1).all(axis=2)
        if occlusion is not None:
            valid &= sample(occlusion, nut).max(axis=2) == 0
        return np.median(np.clip(strength, 0, 48) * valid, axis=-1).max(axis=1)

    def align_frets(self, gray, occlusion, corners):
        matrix = cv2.getPerspectiveTransform(self.reference, corners)
        points = cv2.perspectiveTransform(self.fret_samples.reshape(1, -1, 2), matrix)
        points = points.reshape(1, *self.fret_samples.shape)
        inside = ((points >= 1) & (points < np.array(gray.shape[::-1]) - 1)).all(axis=-1).all(axis=-2)[0]
        if occlusion is not None:
            inside &= sample(occlusion, points)[0].max(axis=-2) == 0
        front, center, back = np.moveaxis(sample(gray, points)[0].astype(np.float32), -2, 0)
        bright = np.clip(np.minimum(center - front, center - back), 0, 32)
        dark = np.clip(np.minimum(front - center, back - center), 0, 32)
        counts = inside.sum(axis=-1)
        scores = np.maximum((bright * inside).sum(axis=-1), (dark * inside).sum(axis=-1)) / np.maximum(counts, 1)
        scores[counts < 5] = 0
        peaks = scores.argmax(axis=-1)
        best = np.take_along_axis(scores, peaks[..., None], axis=-1)[..., 0]
        seen = ((peaks > 0) & (peaks < len(self.fret_offsets) - 1)
                & (best >= np.maximum(3.5, np.median(scores, axis=-1) + 2.0)))
        if np.count_nonzero(seen.any(axis=1)) < 3 or not seen[:2].any() or not seen[-2:].any():
            return None
        a, offsets = self.fret_fit[seen], self.fret_offsets[peaks[seen]]
        weights = np.sqrt(best[seen].clip(max=14))
        change, *_ = np.linalg.lstsq(a * weights[:, None], offsets * weights, rcond=None)
        residual = np.abs(a @ change - offsets)
        consistent = residual <= 2.0
        supported = np.zeros_like(seen)
        supported[seen] = consistent
        if (np.count_nonzero(supported.any(axis=1)) < 3 or not supported[:2].any()
                or not supported[-2:].any() or not supported[:, :2].any() or not supported[:, 2:].any()):
            return None
        change, *_ = np.linalg.lstsq(a[consistent], offsets[consistent], rcond=None)
        world = self.board.to_world(self.reference)
        world[2:, 0] += np.clip(change[0] + np.array([-1, 1]) * change[1], -9, 9)
        adjusted = self.board.to_image(world)
        return cv2.perspectiveTransform(adjusted[None], matrix)[0]

    def fret_before_nut(self, gray, occlusion, corners):
        # A neighboring fret can imitate the nut. A wire on its headstock
        # side is evidence that the candidate starts too far down the neck.
        matrix = cv2.getPerspectiveTransform(self.reference, corners)
        points = cv2.perspectiveTransform(self.prior_wire.reshape(1, -1, 2), matrix).reshape(1, *self.prior_wire.shape)
        valid = ((points >= 1) & (points < np.array(gray.shape[::-1]) - 1)).all(axis=-1).all(axis=-2)[0]
        if occlusion is not None:
            valid &= sample(occlusion, points)[0].max(axis=1) == 0
        front, center, back = sample(gray, points).astype(np.float32)[0].transpose(1, 0, 2)
        ridge = np.maximum(np.minimum(center - front, center - back), np.minimum(front - center, back - center))
        if np.any((valid & (ridge >= 9)).mean(axis=1) >= 0.55):
            return True
        # The actual nut may be too wide for the narrow fret-wire sampler.
        bands = cv2.perspectiveTransform(self.prior_nut.reshape(1, -1, 2), matrix).reshape(self.prior_nut.shape)
        return np.any(self.nut_response(gray, occlusion, bands) >= MIN_NUT_CONTRAST)

    def measure(self, candidates, fret_edges, string_edges, gray, occlusion, sharp):
        projections = np.stack([
            cv2.perspectiveTransform(self.samples[None], cv2.getPerspectiveTransform(self.reference, p))[0]
            for p in candidates
        ])
        sizes = np.cumsum([self.wires.size // 2, self.strings.size // 2, self.nut[0].size // 2])
        wires, strings, nut, flanks = np.split(projections, sizes, axis=1)
        wires = wires.reshape(-1, *self.wires.shape)
        strings = strings.reshape(-1, *self.strings.shape)
        nut = nut.reshape(-1, 1, *self.nut.shape[1:])
        frets = sample(fret_edges, wires).mean(axis=-1)
        string_contrast = sample(string_edges, strings).mean(axis=-1)
        # Keep the original narrow-band score for pose ranking. The wider
        # sampler is reserved for validation so it cannot pull the grid off-center.
        strength = self.nut_response(gray, occlusion, nut)
        fret_score = np.mean(np.sqrt(frets[:, 1:]), axis=1) ** 2
        string_score = np.mean(np.sqrt(string_contrast), axis=1) ** 2
        score = np.minimum(fret_score, string_score) + 0.50 * (fret_score + string_score)
        if sharp:
            center = sample(gray, strings).astype(np.float32)
            sides = sample(gray, flanks.reshape(-1, *self.flanks.shape)).astype(np.float32)
            bright = np.clip(np.min(center[:, :, None] - sides, axis=2), 0, 32)
            dark = np.clip(np.min(sides - center[:, :, None], axis=2), 0, 32)
            if occlusion is not None:
                blocked = sample(occlusion, strings) != 0
                bright[blocked] = dark[blocked] = 0
            ridge = np.maximum(bright.mean(axis=-1), dark.mean(axis=-1))
            score += 8 * np.mean(np.sqrt(ridge), axis=-1)
        return score + 0.20 * frets[:, 0] + 0.48 * strength, strength

    def refine_candidates(self, gray, dx, dy, corners, occlusion):
        pad = 66
        left, top = np.maximum(np.floor(corners.min(axis=0)).astype(int) - pad, 0)
        right, bottom = np.minimum(np.ceil(corners.max(axis=0)).astype(int) + pad, gray.shape[::-1])
        region = np.s_[top:bottom, left:right]
        translation = np.float32([left, top])
        corners = corners - translation
        patch = gray[region]
        blocked = None if occlusion is None else occlusion[region]
        across = ((corners[1] - corners[0]) + (corners[3] - corners[2])) / 2
        along = ((corners[2] - corners[0]) + (corners[3] - corners[1])) / 2
        # The first passes move both strings together. The fine pass can also
        # adjust the four corners independently for a change in perspective.
        shared = np.float32([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 1, 1],
                             [-1, 1, -1, 1], [-1, 1, 0, 0], [0, 0, -1, 1]])
        axes = np.float32([along / np.linalg.norm(along), across / np.linalg.norm(across)])
        wide = (shared[:, None, :, None] * axes[None, :, None]).reshape(-1, 4, 2)
        fine = (np.eye(4)[:, None, :, None] * axes[None, :, None]).reshape(-1, 4, 2)
        phases = []
        for sigma, steps, directions in ((3.0, (9, 5), wide), (1.15, (3, 1.4, 0.7), np.concatenate((wide, fine)))):
            fret_edges = directional_edges(dx[region], dy[region], across, sigma)
            string_edges = directional_edges(dx[region], dy[region], along, sigma)
            directions = np.float32(np.concatenate((np.zeros((1, 4, 2)), directions, -directions)))
            phases.append((fret_edges, string_edges, steps, directions, sigma < 2))
        pitch = (corners[[1, 3]] - corners[[0, 2]]) / 5
        results = []
        for shift in (0.0, -1.0, 1.0):
            guess = corners + pitch[[0, 0, 1, 1]] * shift
            score, strength, adjusted = self.refine(patch, blocked, guess, phases)
            results.append((score, strength, adjusted + translation))
        return results

    def refine(self, gray, occlusion, corners, phases):
        for fret_edges, string_edges, steps, directions, sharp in phases:
            for step in steps:
                for _ in range(4):
                    proposals = corners + step * directions
                    scores, strength = self.measure(proposals, fret_edges, string_edges, gray, occlusion, sharp)
                    best = scores.argmax()
                    if best == 0:
                        break
                    corners = proposals[best]
        return scores[best], strength[best], corners


def find_fretboard(gray, occlusion, board):
    """Search one fresh frame. The caller still confirms the result on live frames."""
    # Keep the coarse search and the corner refinement in a consistent orientation.
    # Convert any match back so live verification uses the actual camera coordinates.
    reverse = board.corners["nut_6"][0] > board.corners["far_6"][0]
    if reverse:
        width = gray.shape[1]
        flipped = {name: (width - 1 - x, y) for name, (x, y) in board.corners.items()}
        search_board = replace(board, corners=flipped)
        search_gray = cv2.flip(gray, 1)
        search_occlusion = cv2.flip(occlusion, 1) if occlusion is not None else None
    else:
        search_board, search_gray, search_occlusion = board, gray, occlusion
    search = GeometrySearch(search_board)
    alignment = FretboardAlignment(search_board)
    candidates = chain(search.local_candidates(search_gray, search_occlusion),
                       search.candidates(search_gray, search_occlusion))
    for corners in candidates:
        if not cv2.isContourConvex(corners[[0, 2, 3, 1]]):
            continue
        proposal = replace(search_board, corners=dict(zip(search_board.corners, corners)))
        offsets = alignment.measure(search_gray, search_occlusion, proposal, recovering=True, visible_nut=True)
        if None not in offsets:
            if reverse:
                corners = corners.copy()
                corners[:, 0] = width - 1 - corners[:, 0]
                return GeometrySearch(board), corners
            return search, corners
    return None
