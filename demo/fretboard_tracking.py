"""Keep the six-point calibration attached to visible fretboard features."""
from dataclasses import replace

import cv2
import numpy as np

from fretcoach import Fretboard, fret_distance
from fretboard_alignment import CONFIRM_FRAMES, FretboardAlignment
from fretboard_search import MIN_NUT_CONTRAST, find_fretboard


CORNER_NAMES = ("nut_6", "nut_1", "far_6", "far_1")
CALIBRATION_NAMES = CORNER_NAMES + ("seven_6", "seven_1")
HOLD_SECONDS = 0.35


def fit_calibration(points):
    """Fit all six observations; keep the tracker's nut/fifth coordinate convention."""
    model = Fretboard({key: points[key] for key in CORNER_NAMES})
    world = []
    for fret in (0, 5, 7):
        u = float(fret_distance(fret, model.scale_mm))
        world.extend((u, model.string_v(string, u)) for string in (6, 1))
    observed = np.float32([points[key] for key in CALIBRATION_NAMES])
    for i in (0, 2):
        if not cv2.isContourConvex(contour(observed[i:i+4])):
            raise ValueError("請依序點琴枕、第五格、第七格的第 6、1 弦")
    matrix, _ = cv2.findHomography(np.float32(world), observed, 0)
    if matrix is None or np.min(np.c_[world, np.ones(6)] @ matrix[2]) <= 0:
        raise ValueError("六點無法對齊，請重新校正")
    fitted = cv2.perspectiveTransform(np.float32([world]), matrix)[0]
    tolerance = max(4, .12 * np.linalg.norm(observed[0] - observed[1]))
    if np.max(np.linalg.norm(fitted - observed, axis=1)) > tolerance:
        raise ValueError("品絲位置不一致，請確認第五格與第七格")
    return dict(zip(CORNER_NAMES, fitted[:4]))


MIN_MATCHES = 8
FLOW_RECHECK_ERROR = 8.0
LOCAL_RETRY_SHIFT = 12.0
RECOVERY_CORNER_TOLERANCE = 6.0
SHORT_RECOVERY_FRAMES = 2 * CONFIRM_FRAMES
PARTIAL_GRACE_FRAMES = 12
FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


def contour(corners):
    return corners[[0, 2, 3, 1]]


def hand_occlusion(shape, hand):
    if hand is None:
        return None
    mask = np.zeros(shape, dtype=np.uint8)
    points = np.round(hand).astype(np.int32)
    if len(points) != 21:
        cv2.fillConvexPoly(mask, cv2.convexHull(points), 255)
        return mask
    palm = cv2.convexHull(points[[0, 1, 5, 9, 13, 17]])
    cv2.fillConvexPoly(mask, palm, 255)
    thickness = max(5, round(np.linalg.norm(hand[5] - hand[17]) * 0.28))
    for finger in FINGERS:
        cv2.polylines(mask, [points[list(finger)]], False, 255, thickness)
    return cv2.dilate(mask, np.ones((5, 5), dtype=np.uint8))


class FretboardTracker:
    def __init__(self, frame, corners, hand, geometry_worker=None):
        if "seven_6" in corners:
            corners = fit_calibration(corners)
        self.last_display = None
        self.missing_since = None
        self.corners = np.float32([corners[name] for name in CORNER_NAMES])
        polygon = contour(self.corners)
        self.area = cv2.contourArea(polygon, oriented=True)
        height, width = frame.shape[:2]
        if (abs(self.area) < 300 or not cv2.isContourConvex(polygon)
                or np.any(self.corners < 0) or np.any(self.corners >= (width, height))):
            raise ValueError("校正範圍無效，請重新點選六點")

        self.edge_lengths = np.linalg.norm(polygon - np.roll(polygon, 1, axis=0), axis=1)
        self.geometry_worker = geometry_worker
        self.geometry_work = None
        self.reset_geometry_search()
        self.reference = Fretboard(dict(zip(CORNER_NAMES, self.corners)))
        self.alignment = FretboardAlignment(self.reference)
        self.recovery_checks = []
        self.playing_area = self.board_region(3)
        # Nearby frets stay visible when the fretting hand covers the first few positions.
        self.feature_area = self.board_region(self.reference.far_fret + 3, margin=1.5)
        self.sift = cv2.SIFT_create(nfeatures=900, contrastThreshold=0.02)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.last_corners = self.corners
        self.lost_frames = 0
        self.out_of_view = False
        self.similarity_frames = 0
        self.flow_error = 0.0
        self.previous_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        occlusion = hand_occlusion(self.previous_gray.shape, hand)
        seed = self.flow_points(self.previous_gray, occlusion, self.feature_area)
        if len(seed) < MIN_MATCHES or not self.well_spread(seed):
            raise ValueError("指板特徵太少，請移開按弦手、讓品絲清楚入鏡後再校正")
        self.points, self.descriptors = self.features(self.previous_gray, occlusion, initial=True)
        self.grips = {}
        self.finger_offsets = {}
        self.tracks = seed, seed
        self.full_anchor = self.previous_gray, self.tracks, self.corners
        # Reserve a separate feature budget for the part beyond the fretting hand.
        rear = self.feature_area.copy()
        rear[[0, 3]] = self.board_region(4)[[1, 2]]
        self.rear_area = rear
        self.rear_anchor = None
        self.seed_rear(self.previous_gray, occlusion)
        self.frames_since_match = 0

    def seed_rear(self, gray, occlusion):
        transform = cv2.getPerspectiveTransform(self.corners, self.last_corners)
        area = cv2.perspectiveTransform(self.rear_area[None], transform)[0]
        dst = self.flow_points(gray, occlusion, area)
        if len(dst) >= 12:
            src = cv2.perspectiveTransform(dst[None], np.linalg.inv(transform))[0]
            if self.well_spread(src):
                self.rear_anchor = gray, (src, dst), self.last_corners.copy()

    def rear_pose(self, gray, occlusion):
        if self.rear_anchor is None:
            return None
        pose = self.follow(gray, occlusion, win_size=(15, 15), levels=2, anchor=self.rear_anchor)
        if pose is None or self.flow_error >= FLOW_RECHECK_ERROR:
            return None
        corners, src, dst, _ = pose
        if (len(src) < 12 or not self.well_spread(src)
                or self.corner_shift(corners, self.last_corners) > LOCAL_RETRY_SHIFT):
            return None
        # Never promote a rear-only estimate to a full-board calibration.
        return corners, src, dst, False

    def display_board(self, board, now):
        """Hold the last verified grid for display only, never for scoring."""
        if board is not None:
            self.last_display = board
            self.missing_since = None
        elif self.out_of_view:
            self.last_display = None
        elif self.missing_since is None:
            self.missing_since = now
        elif now - self.missing_since >= HOLD_SECONDS:
            self.last_display = None
        return self.last_display

    def board_region(self, fret, margin=0):
        u = float(fret_distance(fret, self.reference.scale_mm))
        return self.reference.to_image([
            [0, -margin], [u, self.reference.string_v(6, u) - margin],
            [u, self.reference.string_v(1, u) + margin], [0, self.reference.span_nut_mm + margin],
        ])

    def flow_points(self, gray, occlusion, polygon):
        mask = np.zeros_like(gray)
        cv2.fillConvexPoly(mask, np.round(polygon).astype(np.int32), 255)
        if occlusion is not None:
            mask[occlusion != 0] = 0
        points = cv2.goodFeaturesToTrack(gray, 180, 0.008, 4, mask=mask)
        return points.reshape(-1, 2) if points is not None else np.empty((0, 2), dtype=np.float32)

    def features(self, gray, occlusion, initial=False):
        height, width = gray.shape
        search = self.feature_area if initial else self.last_corners
        span_px = np.max(np.ptp(search, axis=0))
        padding = max(16, span_px * (0.26 if self.lost_frames < 3 else 0.55))
        left, top = np.maximum(np.floor(search.min(axis=0) - padding), 0).astype(int)
        right, bottom = np.minimum(np.ceil(search.max(axis=0) + padding), (width, height)).astype(int)
        if not initial and self.lost_frames >= 5:
            left, top, right, bottom = 0, 0, width, height
        if left >= right or top >= bottom:
            return np.empty((0, 2), dtype=np.float32), None

        gray = gray[top:bottom, left:right]
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        offset = np.float32([left, top])
        if initial:
            mask.fill(0)
            cv2.fillConvexPoly(mask, np.round(self.feature_area - offset).astype(np.int32), 255)
        if occlusion is not None:
            mask[occlusion[top:bottom, left:right] != 0] = 0
        keypoints, descriptors = self.sift.detectAndCompute(gray, mask)
        return np.float32([p.pt for p in keypoints]).reshape(-1, 2) + offset, descriptors

    def well_spread(self, points):
        along, across = np.ptp(self.reference.to_world(points), axis=0)
        return along >= 60 and across >= self.reference.span_nut_mm * 0.35

    def covers_board(self, points):
        world = self.reference.to_world(points)
        near, far = world[:, 0].min(), world[:, 0].max()
        length = float(fret_distance(self.reference.far_fret, self.reference.scale_mm))
        return (near <= length * 0.55 and far >= length * 0.75 and far - near >= length * 0.65
                and np.ptp(world[:, 1]) >= self.reference.span_nut_mm * 0.50)

    @staticmethod
    def corner_shift(a, b):
        return np.max(np.linalg.norm(a - b, axis=1))

    def learn_grip(self, frame, hand, chord, anchors):
        """Save visible wood/fret features in calibration coordinates, excluding fingers."""
        if hand is None or self.lost_frames:
            return "請讓格線穩定且手入鏡"
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        transform = cv2.getPerspectiveTransform(self.corners, self.last_corners)
        polygon = cv2.perspectiveTransform(self.feature_area[None], transform)[0]
        visible = self.flow_points(gray, hand_occlusion(gray.shape, hand), polygon)
        if len(visible) < 12:
            return "請露出更多品絲，再按空白鍵"
        src = cv2.perspectiveTransform(visible[None], np.linalg.inv(transform))[0]
        if not self.well_spread(src):
            return "請露出更多品絲，再按空白鍵"
        anchors[chord] = gray, (src, visible), self.last_corners.copy()
        return None

    def grip_pose(self, gray, occlusion, chord):
        anchor = self.grips.get(chord, self.full_anchor)
        pose = self.follow(gray, occlusion, levels=2, anchor=anchor)
        if (pose is not None and len(pose[1]) >= 12 and self.well_spread(pose[1])
                and self.flow_error < FLOW_RECHECK_ERROR
                and self.corner_shift(pose[0], self.last_corners) <= LOCAL_RETRY_SHIFT):
            return pose
        return None

    def update(self, frame, hand, chord=None):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        occlusion = hand_occlusion(gray.shape, hand)
        self.out_of_view = False
        recovering = self.lost_frames > 0
        pose = None
        if not recovering:
            pose = self.track_pose(gray, occlusion)
        if (pose is None or not pose[3]) and not self.out_of_view and self.lost_frames <= SHORT_RECOVERY_FRAMES:
            rear = self.rear_pose(gray, occlusion)
            if rear is not None:
                pose = rear
                self.recovery_checks.clear()
                self.reset_geometry_search()
        if recovering and pose is None:
            pose = self.recover(gray, occlusion)
        if (pose is None and not self.out_of_view and self.lost_frames <= SHORT_RECOVERY_FRAMES
                and (hand is not None or chord in self.grips)):
            pose = self.grip_pose(gray, occlusion, chord)
            if pose is not None:
                self.recovery_checks.clear()
                self.reset_geometry_search()
        if pose is None:
            self.lost_frames += 1
            if not recovering:
                self.alignment.reset()
                self.recovery_checks.clear()
            return None

        self.last_corners, src, dst, full_pose = pose
        self.similarity_frames = 0 if full_pose else self.similarity_frames + 1
        wide_pose = full_pose and self.covers_board(src)
        if wide_pose and len(src) < 64:
            # Keep the original board coordinates for new, currently visible features.
            transform = cv2.getPerspectiveTransform(self.corners, self.last_corners)
            polygon = cv2.perspectiveTransform(self.feature_area[None], transform)[0]
            seed = self.flow_points(gray, occlusion, polygon)
            if len(seed) > len(src):
                src = cv2.perspectiveTransform(seed[None], np.linalg.inv(transform))[0]
                dst = seed
        self.tracks = src, dst
        self.previous_gray = gray
        if wide_pose:
            self.full_anchor = gray, self.tracks, self.last_corners
            self.seed_rear(gray, occlusion)
        self.lost_frames = 0
        self.out_of_view = False
        board = replace(self.reference, corners=dict(zip(CORNER_NAMES, self.last_corners)))
        # Keep optical flow and reference matches in the original tracking coordinates.
        if recovering:
            self.frames_since_match = 0
            return self.alignment.correct(board)
        return self.alignment.refine(gray, occlusion, board)

    def track_pose(self, gray, occlusion):
        pose = self.follow(gray, occlusion)
        self.frames_since_match += 1
        matched = None
        partial = pose is not None and not pose[3]
        check_partial = partial and (self.similarity_frames == 0 or self.frames_since_match >= 4)
        if (pose is None or check_partial
                or self.flow_error >= FLOW_RECHECK_ERROR or self.frames_since_match >= 12):
            matched = self.match(gray, occlusion)
            if matched is not None:
                # The original calibration can correct drift in the rolling optical-flow tracks.
                if (pose is None or (len(matched[1]) >= 2 * MIN_MATCHES and self.covers_board(matched[1]))
                        or self.corner_shift(matched[0], pose[0]) < 9):
                    pose = matched
                elif self.flow_error >= FLOW_RECHECK_ERROR or partial or not self.covers_board(pose[1]):
                    # A weak reference match can land on a repeated fret. If the
                    # hand limits feature coverage, use the current fret and string
                    # alignment to decide whether the local flow is still reliable.
                    if not self.aligned_local_pose(gray, occlusion, pose[0]):
                        pose = None
            self.frames_since_match = 0
        if pose is None and matched is None and not self.out_of_view:
            # Wider flow can latch onto a neighboring fret. Only use it for small, clean moves.
            pose = self.follow(gray, occlusion, win_size=(25, 25), levels=3)
            if pose is None and not self.out_of_view and self.full_anchor[0] is not self.previous_gray:
                pose = self.follow(gray, occlusion, win_size=(25, 25), levels=3, from_full=True)
            if pose is not None and (self.flow_error >= FLOW_RECHECK_ERROR
                                     or self.corner_shift(pose[0], self.last_corners) > LOCAL_RETRY_SHIFT):
                pose = None
        return pose

    def recovery_poses(self, gray, occlusion):
        # previous_gray and its points stay on the last accepted image until we recover.
        if occlusion is not None and self.lost_frames <= SHORT_RECOVERY_FRAMES:
            # A small window can keep tracking the visible frets beside a hand
            # when a wider one would include the moving fingers.
            pose = self.follow(gray, occlusion)
            if (pose is not None and self.flow_error < FLOW_RECHECK_ERROR
                    and self.corner_shift(pose[0], self.last_corners) <= LOCAL_RETRY_SHIFT):
                yield pose
        for from_full in (False, True):
            if from_full and self.full_anchor[0] is self.previous_gray:
                break
            pose = self.follow(gray, occlusion, win_size=(35, 35), levels=3, from_full=from_full)
            if pose is not None and self.flow_error < FLOW_RECHECK_ERROR:
                yield pose
        pose = self.match(gray, occlusion)
        if pose is not None:
            yield pose

    def recover_locally(self, gray, occlusion):
        for pose in self.recovery_poses(gray, occlusion):
            offsets = self.local_alignment(gray, occlusion, pose[0])
            if None not in offsets:
                return pose, offsets
        return None

    def recover(self, gray, occlusion):
        # A short gap with strong, distributed flow does not need line-search confirmation.
        # Keep the full geometric recovery for occlusion, drift, and larger movements.
        if self.lost_frames <= SHORT_RECOVERY_FRAMES:
            pose = self.follow(gray, occlusion)
            if (pose is not None and pose[3] and self.covers_board(pose[1])
                    and len(pose[1]) >= 2 * MIN_MATCHES
                    and self.flow_error < FLOW_RECHECK_ERROR / 2
                    and self.corner_shift(pose[0], self.last_corners) <= LOCAL_RETRY_SHIFT):
                self.recovery_checks.clear()
                self.reset_geometry_search()
                return pose
        # During a brief interruption, prefer the last accepted view. A result
        # arriving from the slower full-frame scan should not interrupt a local recovery.
        if self.lost_frames <= SHORT_RECOVERY_FRAMES:
            local = self.recover_locally(gray, occlusion)
            geometry = None if local is not None else self.recover_geometry(gray, occlusion)
        else:
            geometry = self.recover_geometry(gray, occlusion)
            local = None if geometry is not None else self.recover_locally(gray, occlusion)
        candidate = local or geometry
        if candidate is None:
            self.recovery_checks.clear()
            self.start_geometry_search(gray, occlusion)
            return None

        pose, offsets = candidate
        corners = pose[0]
        self.out_of_view = False
        tolerance = self.alignment.along.tolerance, self.alignment.across.tolerance
        if (not self.consistent_recovery_motion(corners)
                or any(np.any(np.abs(np.subtract(offsets, prior_offsets)) > tolerance)
                       for _, prior_offsets in self.recovery_checks)):
            self.recovery_checks.clear()
        self.recovery_checks.append((corners, offsets))
        if len(self.recovery_checks) < CONFIRM_FRAMES:
            if geometry is None and self.lost_frames >= CONFIRM_FRAMES:
                self.start_geometry_search(gray, occlusion)
            return None
        du, dv = np.median([offsets for _, offsets in self.recovery_checks], axis=0)
        self.alignment.along.confirm(float(du))
        self.alignment.across.confirm(float(dv))
        self.recovery_checks.clear()
        self.reset_geometry_search()
        return pose

    def consistent_recovery_motion(self, corners):
        if not self.recovery_checks:
            return True
        previous = self.recovery_checks[-1][0]
        if self.corner_shift(corners, previous) > LOCAL_RETRY_SHIFT:
            return False
        if len(self.recovery_checks) == 1:
            return True
        # Compare changes in motion, so a neck that is still moving can pass.
        earlier = self.recovery_checks[-2][0]
        predicted = previous + (previous - earlier)
        return self.corner_shift(corners, predicted) <= RECOVERY_CORNER_TOLERANCE

    def reset_geometry_search(self):
        if self.geometry_work is not None:
            self.geometry_work.cancel()
        self.geometry_work = None
        self.geometry_candidate = None
        self.next_geometry_scan = 1

    def start_geometry_search(self, gray, occlusion):
        if self.geometry_work is not None or self.lost_frames < self.next_geometry_scan:
            return
        self.next_geometry_scan = self.lost_frames + 6
        reference = replace(self.reference, corners=dict(zip(CORNER_NAMES, self.last_corners)))
        if self.geometry_worker is None:
            self.geometry_candidate = find_fretboard(gray, occlusion, reference)
        else:
            self.geometry_work = self.geometry_worker.submit(find_fretboard, gray, occlusion, reference)

    def recover_geometry(self, gray, occlusion):
        if self.geometry_work is not None and self.geometry_work.done():
            self.geometry_candidate = self.geometry_work.result()
            self.geometry_work = None
        if self.geometry_candidate is None:
            return None
        search, guess = self.geometry_candidate
        # The search may have finished a few frames later. Evidence must come
        # from the camera frame being displayed, including during confirmation.
        result = self.verify_geometry(gray, occlusion, search, guess)
        if result is None:
            for nearby in search.nearby_nut_guesses(gray, occlusion, guess):
                result = self.verify_geometry(gray, occlusion, search, nearby)
                if result is not None:
                    break
        self.geometry_candidate = (search, result[0][0]) if result is not None else None
        return result

    def verify_geometry(self, gray, occlusion, search, guess):
        corners = search.align_frets(gray, occlusion, guess)
        if (corners is not None and self.corner_shift(corners, guess) <= RECOVERY_CORNER_TOLERANCE
                and search.nut_strength(gray, occlusion, corners) >= MIN_NUT_CONTRAST
                and not search.fret_before_nut(gray, occlusion, corners)):
            transform = cv2.getPerspectiveTransform(self.corners, corners)
            verified = self.checked_corners(transform, gray.shape)
            if verified is not None:
                board = replace(self.reference, corners=dict(zip(CORNER_NAMES, verified)))
                offsets = self.alignment.measure(gray, occlusion, board, recovering=True, visible_nut=True)
                if None not in offsets:
                    polygon = cv2.perspectiveTransform(self.feature_area[None], transform)[0]
                    dst = self.flow_points(gray, occlusion, polygon)
                    src = cv2.perspectiveTransform(dst[None], np.linalg.inv(transform))[0] if len(dst) else dst
                    if len(src) >= MIN_MATCHES and self.covers_board(src):
                        return (verified, src, dst, True), offsets
        return None

    def follow(self, gray, occlusion, win_size=(21, 21), levels=3, from_full=False, anchor=None):
        anchor_gray, anchor_tracks, anchor_corners = anchor or self.full_anchor
        previous_gray, tracks = (anchor_gray, anchor_tracks) if from_full or anchor is not None else (self.previous_gray, self.tracks)
        if previous_gray.shape != gray.shape:
            return None
        src, old = tracks
        expected = len(src)
        if occlusion is not None:
            x, y = old.astype(int).T
            expected = int(np.count_nonzero(occlusion[y, x] == 0))
        dst, found, error = cv2.calcOpticalFlowPyrLK(previous_gray, gray, old, None,
                                                     winSize=win_size, maxLevel=levels)
        if dst is None or found is None or error is None:
            return None
        error = error.ravel()
        good = found.ravel().astype(bool) & (error < 22)
        error = error[good]
        src, old, dst = src[good], old[good], dst[good]
        if len(src) < 6:
            return None
        back, found, _ = cv2.calcOpticalFlowPyrLK(gray, previous_gray, dst, None,
                                                winSize=win_size, maxLevel=levels)
        if back is None or found is None:
            return None
        good = found.ravel().astype(bool) & (np.linalg.norm(back - old, axis=1) < 1.2)
        height, width = gray.shape
        good &= np.isfinite(dst).all(axis=1) & (dst >= 0).all(axis=1) & (dst < (width, height)).all(axis=1)
        if occlusion is not None:
            x, y = dst[good].astype(int).T
            good[good] = occlusion[y, x] == 0
        if np.count_nonzero(good) < 6:
            return None
        self.flow_error = float(np.median(error[good]))
        src, old, dst = src[good], old[good], dst[good]
        pose = self.fit_pose(src, dst, gray.shape) if self.covers_board(src) else None
        # A sudden collapse can be optical flow locking onto a neighboring fret.
        # Require another match before trusting a pose supported by so few old points.
        if pose is not None and len(pose[1]) < expected * 0.26:
            return None
        if pose is not None or self.out_of_view:
            return pose
        partial = self.follow_partial(src, dst, anchor_corners, gray.shape)
        if anchor is not None or partial is None or self.similarity_frames < PARTIAL_GRACE_FRAMES:
            return partial
        # After a sustained occlusion, require visible frets and strings before
        # continuing to use motion measured on just part of the neck.
        return partial if self.aligned_local_pose(gray, occlusion, partial[0]) else None

    def aligned_local_pose(self, gray, occlusion, corners):
        if (self.flow_error >= FLOW_RECHECK_ERROR
                or self.corner_shift(corners, self.last_corners) > LOCAL_RETRY_SHIFT):
            return False
        du, dv = self.local_alignment(gray, occlusion, corners)
        return (du is not None and abs(du - self.alignment.along.value) <= 2 * self.alignment.along.tolerance
                and dv is not None and abs(dv - self.alignment.across.value) <= 2 * self.alignment.across.tolerance)

    def local_alignment(self, gray, occlusion, corners):
        board = replace(self.reference, corners=dict(zip(CORNER_NAMES, corners)))
        partly_covered = False
        if occlusion is not None and self.corner_shift(corners, self.last_corners) <= LOCAL_RETRY_SHIFT:
            prior = board.to_world(self.last_corners)[:, 1]
            current = board.to_world(corners)[:, 1]
            # With an outside string hidden, only trust poses within less than
            # half a string interval of the last verified position.
            partly_covered = np.max(np.abs(prior - current)) < board.span_nut_mm * 0.08
        return self.alignment.measure(gray, occlusion, board, recovering=True, partly_covered=partly_covered)

    def follow_partial(self, src, dst, anchor_corners, shape):
        # Fit relative to the last well-supported pose to preserve its perspective.
        anchor_transform = cv2.getPerspectiveTransform(self.corners, anchor_corners)
        anchor_points = cv2.perspectiveTransform(src[None], anchor_transform)[0]
        matrix, inliers = cv2.estimateAffinePartial2D(anchor_points, dst, ransacReprojThreshold=2.5)
        if matrix is None or inliers is None:
            return None
        inliers = inliers.ravel().astype(bool)
        if inliers.sum() < 6:
            return None
        center = np.mean(anchor_points[inliers], axis=0)
        deformation = matrix[:, :2] - np.eye(2)
        change = np.max(np.linalg.norm((anchor_corners - center) @ deformation.T, axis=1))
        # Sustained partial tracking is checked against the strings and frets in follow().
        # With enough well-spread points, that path can preserve a real change in neck angle.
        linear = np.eye(2) + deformation * min(1.0, 6.0 / max(change, 0.01))
        if self.similarity_frames >= PARTIAL_GRACE_FRAMES and self.well_spread(src[inliers]):
            linear = matrix[:, :2]
        motion = dst - anchor_points @ linear.T
        shift = np.median(motion[inliers], axis=0)
        inliers = np.linalg.norm(motion - shift, axis=1) < 2.5
        if (inliers.sum() < 6 or inliers.mean() < 0.8
                or np.ptp(self.reference.to_world(src[inliers])[:, 0]) < 32):
            return None
        transform = np.eye(3)
        transform[:2, :2] = linear
        transform[:2, 2] = np.median(motion[inliers], axis=0)
        corners = self.checked_corners(transform @ anchor_transform, shape)
        return (corners, src[inliers], dst[inliers], False) if corners is not None else None

    def match(self, gray, occlusion):
        if self.descriptors is None or len(self.points) < MIN_MATCHES:
            return None
        current, descriptors = self.features(gray, occlusion)
        if len(current) < MIN_MATCHES:
            return None
        pairs = self.matcher.knnMatch(self.descriptors, descriptors, k=2)
        # Repeated frets can point several candidates to one feature; keep its closest match.
        matches = {}
        for pair in pairs:
            if len(pair) != 2:
                continue
            best, runner_up = pair
            previous = matches.get(best.trainIdx)
            if best.distance < 0.75 * runner_up.distance and (previous is None or best.distance < previous.distance):
                matches[best.trainIdx] = best
        if len(matches) < MIN_MATCHES:
            return None

        src = np.float32([self.points[m.queryIdx] for m in matches.values()])
        dst = np.float32([current[m.trainIdx] for m in matches.values()])
        return self.fit_pose(src, dst, gray.shape)

    def fit_pose(self, src, dst, shape):
        if len(src) < MIN_MATCHES:
            return None
        similarity, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=2.5)
        best = self.checked_fit(similarity, inliers, src, dst, shape, minimum=0.65)
        best_error = self.fit_error(similarity, src, dst) if best is not None else np.inf
        if best_error < 0.16:
            return best
        # A cluster on one part of the neck cannot constrain perspective over all five frets.
        if self.covers_board(src):
            affine, inliers = cv2.estimateAffine2D(src, dst, ransacReprojThreshold=2.5)
            pose = self.checked_fit(affine, inliers, src, dst, shape, minimum=0.65, wide=True)
            if pose is not None:
                # Extra degrees of freedom must improve the fit beyond typical feature noise.
                error = self.fit_error(affine, src, dst) + 0.20
                if error < best_error:
                    best, best_error = pose, error
            matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.5)
            pose = self.checked_fit(matrix, inliers, src, dst, shape, minimum=0.55, wide=True)
            if pose is not None and self.fit_error(matrix, src, dst) + 0.40 < best_error:
                return pose
        return best

    @staticmethod
    def fit_error(matrix, src, dst):
        projected = (cv2.transform(src[None], matrix) if matrix.shape == (2, 3)
                     else cv2.perspectiveTransform(src[None], matrix))[0]
        squared = np.sum((projected - dst) ** 2, axis=1)
        return float(np.mean(np.minimum(squared, 2.5 ** 2)))

    def checked_fit(self, matrix, inliers, src, dst, shape, *, minimum, wide=False):
        if matrix is None or inliers is None:
            return None
        inliers = inliers.ravel().astype(bool)
        if inliers.sum() < MIN_MATCHES or inliers.mean() < minimum:
            return None
        source, target = src[inliers], dst[inliers]
        if not (self.covers_board(source) if wide else self.well_spread(source)):
            return None
        if matrix.shape == (2, 3):
            matrix = np.vstack((matrix, [0, 0, 1]))
        corners = self.checked_corners(matrix, shape)
        return (corners, source, target, True) if corners is not None else None

    def checked_corners(self, matrix, shape):
        projected = cv2.perspectiveTransform(self.corners[None], matrix)[0]
        if not np.isfinite(projected).all():
            return None
        polygon = contour(projected)
        area = cv2.contourArea(polygon, oriented=True)
        edges = np.linalg.norm(polygon - np.roll(polygon, 1, axis=0), axis=1) / self.edge_lengths
        if (not cv2.isContourConvex(polygon) or not 0.5 <= area / self.area <= 2.0
                or np.any(edges < 0.55) or np.any(edges > 1.8)):
            return None
        playable = cv2.perspectiveTransform(self.playing_area[None], matrix)[0]
        if not np.isfinite(playable).all() or not cv2.isContourConvex(playable):
            return None
        height, width = shape
        if np.any(playable < 0) or np.any(playable >= (width, height)):
            viewport = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
            visible, _ = cv2.intersectConvexConvex(playable, viewport)
            if visible < cv2.contourArea(playable) * 0.90:
                self.out_of_view = True
                return None
        return projected
