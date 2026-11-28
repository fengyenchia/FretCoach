"""Keep the four-point calibration attached to visible fretboard features."""
import cv2
import numpy as np

from fretcoach import Fretboard, fret_distance


CORNER_NAMES = ("nut_6", "nut_1", "far_6", "far_1")
MIN_MATCHES = 8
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
    def __init__(self, frame, corners, hand, guitar):
        self.corners = np.float32([corners[name] for name in CORNER_NAMES])
        polygon = contour(self.corners)
        self.area = cv2.contourArea(polygon, oriented=True)
        height, width = frame.shape[:2]
        if (abs(self.area) < 300 or not cv2.isContourConvex(polygon)
                or np.any(self.corners < 0) or np.any(self.corners >= (width, height))):
            raise ValueError("四個點沒有圍出指板，請照順序重點琴枕和第五格")

        self.edge_lengths = np.linalg.norm(polygon - np.roll(polygon, 1, axis=0), axis=1)
        self.set_guitar(guitar)
        self.sift = cv2.SIFT_create(nfeatures=900, contrastThreshold=0.02)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.last_corners = self.corners
        self.lost_frames = 0
        self.out_of_view = False
        self.similarity_frames = 0
        self.previous_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        occlusion = hand_occlusion(self.previous_gray.shape, hand)
        seed = self.flow_points(self.previous_gray, occlusion, self.feature_area)
        if len(seed) < MIN_MATCHES or not self.well_spread(seed):
            raise ValueError("指板特徵太少，請移開按弦手、讓品絲清楚入鏡後再校正")
        self.points, self.descriptors = self.features(self.previous_gray, occlusion, initial=True)
        self.tracks = seed, seed
        self.full_anchor = self.previous_gray, self.tracks
        self.frames_since_match = 0

    def set_guitar(self, guitar):
        """Rebuild the board geometry without moving the calibrated camera points."""
        self.guitar = guitar
        self.reference = Fretboard(dict(zip(CORNER_NAMES, self.corners)), **guitar)
        self.playing_area = self.board_region(3)
        # Nearby frets stay visible when the fretting hand covers the first few positions.
        self.feature_area = self.board_region(7, margin=1.5)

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

    def update(self, frame, hand):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        occlusion = hand_occlusion(gray.shape, hand)
        self.out_of_view = False
        pose = self.follow(gray, occlusion)
        if pose is None and not self.out_of_view:
            pose = self.follow(gray, occlusion, win_size=(25, 25), levels=3)
        self.frames_since_match += 1
        if pose is None or self.frames_since_match >= 12:
            matched = self.match(gray, occlusion)
            if matched is not None and (pose is None or np.max(np.linalg.norm(matched[0] - pose[0], axis=1)) < 9):
                pose = matched
            self.frames_since_match = 0
        if pose is None and self.full_anchor[0] is not self.previous_gray:
            # A hand may have hidden every point from the wider, reliable pose.
            pose = self.follow(gray, occlusion, win_size=(25, 25), levels=3, from_full=True)
        if pose is None:
            self.lost_frames += 1
            return None
        self.last_corners, src, dst, full_pose = pose
        self.similarity_frames = 0 if full_pose else self.similarity_frames + 1
        if full_pose and len(src) < 32:
            # Keep the original board coordinates for new, currently visible features.
            transform = cv2.getPerspectiveTransform(self.corners, self.last_corners)
            polygon = cv2.perspectiveTransform(self.feature_area[None], transform)[0]
            seed = self.flow_points(gray, occlusion, polygon)
            if len(seed) > len(src):
                src = cv2.perspectiveTransform(seed[None], np.linalg.inv(transform))[0]
                dst = seed
        self.tracks = src, dst
        self.previous_gray = gray
        if full_pose:
            self.full_anchor = gray, self.tracks
        self.lost_frames = 0
        self.out_of_view = False
        return Fretboard(dict(zip(CORNER_NAMES, self.last_corners)), **self.guitar)

    def follow(self, gray, occlusion, win_size=(15, 15), levels=1, from_full=False):
        previous_gray, tracks = self.full_anchor if from_full else (self.previous_gray, self.tracks)
        if previous_gray.shape != gray.shape:
            return None
        src, old = tracks
        expected = len(src)
        if occlusion is not None:
            x, y = old.astype(int).T
            expected = int(np.count_nonzero(occlusion[y, x] == 0))
        dst, found, error = cv2.calcOpticalFlowPyrLK(previous_gray, gray, old, None,
                                                     winSize=win_size, maxLevel=levels)
        good = found.ravel().astype(bool) & (error.ravel() < 22)
        src, old, dst = src[good], old[good], dst[good]
        if len(src) < 6:
            return None
        back, found, _ = cv2.calcOpticalFlowPyrLK(gray, previous_gray, dst, None,
                                                winSize=win_size, maxLevel=levels)
        good = found.ravel().astype(bool) & (np.linalg.norm(back - old, axis=1) < 1.2)
        height, width = gray.shape
        good &= np.isfinite(dst).all(axis=1) & (dst >= 0).all(axis=1) & (dst < (width, height)).all(axis=1)
        if occlusion is not None:
            x, y = dst[good].astype(int).T
            good[good] = occlusion[y, x] == 0
        src, old, dst = src[good], old[good], dst[good]
        pose = self.fit_pose(src, dst, gray.shape)
        # A sudden collapse can be optical flow locking onto a neighboring fret.
        # Require another match before trusting a pose supported by so few old points.
        if pose is not None and len(pose[1]) < expected * 0.26:
            return None
        if pose is not None or from_full or self.out_of_view or len(src) < 6 or self.similarity_frames >= 12:
            return pose
        # A narrow group of points cannot constrain a new perspective transform.
        # Continue the last reliable shape briefly if it moves as one rigid patch.
        matrix, inliers = cv2.estimateAffinePartial2D(old, dst, ransacReprojThreshold=1.5)
        if matrix is None:
            return None
        inliers = inliers.ravel().astype(bool)
        if (inliers.sum() < 6 or inliers.mean() < 0.8
                or np.ptp(self.reference.to_world(src[inliers])[:, 0]) < 32
                or not 0.85 <= np.linalg.norm(matrix[:, 0]) <= 1.18):
            return None
        previous = cv2.getPerspectiveTransform(self.corners, self.last_corners)
        transform = np.vstack((matrix, [0, 0, 1])) @ previous
        corners = self.checked_corners(transform, gray.shape)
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
        matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.5)
        if matrix is None:
            return None
        inliers = inliers.ravel().astype(bool)
        if inliers.sum() < MIN_MATCHES or inliers.mean() < 0.55 or not self.well_spread(src[inliers]):
            return None
        corners = self.checked_corners(matrix, shape)
        return (corners, src[inliers], dst[inliers], True) if corners is not None else None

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
