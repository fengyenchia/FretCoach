// Camera and calibration points use the displayed ImageData's pixel coordinates.
const MIN_POINTS = 8;
const IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const PALM = [0, 1, 5, 9, 13, 17];
const DISTAL_FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const fretDistance = (fret, scale) => scale * (1 - 2 ** (-fret / 12));
const polygon = (corners) => [corners[0], corners[2], corners[3], corners[1]];
const finitePoint = (p) => Number.isFinite(p?.x) && Number.isFinite(p?.y);
const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const cross = (a, b, c) => (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);

function area(points) {
  return points.reduce((sum, p, i) => {
    const q = points[(i + 1) % points.length];
    return sum + p.x * q.y - p.y * q.x;
  }, 0) / 2;
}

function convexQuad(points) {
  if (points.length !== 4 || !points.every(finitePoint)) return false;
  const turns = points.map((p, i) => cross(p, points[(i + 1) % 4], points[(i + 2) % 4]));
  return turns.every((v) => v > 1e-7) || turns.every((v) => v < -1e-7);
}

function validNeckQuad(corners) {
  if (!convexQuad(polygon(corners))) return false;
  const width = distance(corners[0], corners[1]) + distance(corners[2], corners[3]);
  const length = distance(corners[0], corners[2]) + distance(corners[1], corners[3]);
  return length >= 1.2 * width;
}

// Solve the eight coefficients of a 3×3 homography with h22 fixed at 1.
function homography(from, to) {
  const rows = from.flatMap(({ x, y }, i) => {
    const { x: u, y: v } = to[i];
    return [[x, y, 1, 0, 0, 0, -u * x, -u * y, u],
            [0, 0, 0, x, y, 1, -v * x, -v * y, v]];
  });
  for (let j = 0; j < 8; j++) {
    let pivot = j;
    for (let i = j + 1; i < 8; i++) if (Math.abs(rows[i][j]) > Math.abs(rows[pivot][j])) pivot = i;
    if (Math.abs(rows[pivot][j]) < 1e-10) throw new Error("校正點太接近，請重新標記指板。");
    [rows[j], rows[pivot]] = [rows[pivot], rows[j]];
    const divisor = rows[j][j];
    for (let k = j; k < 9; k++) rows[j][k] /= divisor;
    for (let i = 0; i < 8; i++) {
      if (i === j) continue;
      const factor = rows[i][j];
      for (let k = j; k < 9; k++) rows[i][k] -= factor * rows[j][k];
    }
  }
  return [...rows.map((r) => r[8]), 1];
}

function project(h, { x, y }) {
  const z = h[6] * x + h[7] * y + h[8];
  return { x: (h[0] * x + h[1] * y + h[2]) / z, y: (h[3] * x + h[4] * y + h[5]) / z };
}

export class Fretboard {
  constructor(corners, { scaleMm = 645, spanNutMm = 36.5, farFret = 5 } = {}) {
    if (!Array.isArray(corners) || corners.length !== 4 || !validNeckQuad(corners)) {
      throw new Error("四個校正點未形成指板，請依序標記琴枕和第 5 格。");
    }
    if (!Number.isFinite(scaleMm) || scaleMm <= 0 || !Number.isFinite(spanNutMm) || spanNutMm <= 0
        || !Number.isInteger(farFret) || farFret < 1) throw new Error("指板規格無法使用。");
    this.corners = corners.map(({ x, y }) => ({ x, y }));
    this.scaleMm = scaleMm;
    this.spanNutMm = spanNutMm;
    this.farFret = farFret;
    const u = fretDistance(farFret, scaleMm);
    const world = [{ x: 0, y: 0 }, { x: 0, y: spanNutMm },
      { x: u, y: this.stringV(6, u) }, { x: u, y: this.stringV(1, u) }];
    this.toImage = homography(world, this.corners);
    this.toWorld = homography(this.corners, world);
  }

  span(u) {
    return this.spanNutMm + 0.35 * u / (this.scaleMm / 17.817);
  }

  stringV(stringNumber, u) {
    const span = this.span(u);
    return -(span - this.spanNutMm) / 2 + (6 - stringNumber) * span / 5;
  }

  point(stringNumber, fretNumber, fraction = 1) {
    const high = fretDistance(fretNumber, this.scaleMm);
    const low = fretNumber === 0 ? 0 : fretDistance(fretNumber - 1, this.scaleMm);
    const u = low + (high - low) * fraction;
    return this.imagePoint(u, this.stringV(stringNumber, u));
  }

  worldPoint(x, y) {
    return project(this.toWorld, { x, y });
  }

  imagePoint(u, v) {
    return project(this.toImage, { x: u, y: v });
  }
}

function pointMat(cv, points, integers = false) {
  return cv.matFromArray(points.length, 1, integers ? cv.CV_32SC2 : cv.CV_32FC2,
    points.flatMap(({ x, y }) => integers ? [Math.round(x), Math.round(y)] : [x, y]));
}

function readPoints(mat) {
  const values = mat.data32F;
  return Array.from({ length: values.length / 2 }, (_, i) => ({ x: values[2 * i], y: values[2 * i + 1] }));
}

function grayFrame(cv, imageData) {
  const rgba = cv.matFromImageData(imageData);
  const gray = new cv.Mat();
  try {
    cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
    return gray;
  } catch (error) {
    gray.delete();
    throw error;
  } finally {
    rgba.delete();
  }
}

function hull(points) {
  const sorted = [...points].sort((a, b) => a.x - b.x || a.y - b.y);
  function half(list) {
    const result = [];
    for (const p of list) {
      while (result.length > 1 && cross(result.at(-2), result.at(-1), p) <= 0) result.pop();
      result.push(p);
    }
    return result.slice(0, -1);
  }
  return [...half(sorted), ...half(sorted.reverse())];
}

function fillPolygon(cv, mask, points, color) {
  if (points.length < 3) return;
  const mat = pointMat(cv, points, true);
  try {
    cv.fillConvexPoly(mask, mat, new cv.Scalar(color));
  } finally {
    mat.delete();
  }
}

function inside(point, width, height) {
  return finitePoint(point) && point.x >= 0 && point.y >= 0 && point.x < width && point.y < height;
}

function visible(point, gray, handMask) {
  return inside(point, gray.cols, gray.rows)
    && (!handMask || handMask.data[Math.floor(point.y) * gray.cols + Math.floor(point.x)] !== 0);
}

function handVisibility(cv, gray, points) {
  if (!Array.isArray(points) || points.length < 3 || !points.every(finitePoint)) return null;
  const mask = new cv.Mat(gray.rows, gray.cols, cv.CV_8UC1, new cv.Scalar(255));
  try {
    if (points.length !== 21) {
      fillPolygon(cv, mask, hull(points), 0);
    } else {
      fillPolygon(cv, mask, hull(PALM.map((i) => points[i])), 0);
      const width = Math.max(7, Math.round(distance(points[5], points[17]) * 0.28) + 4);
      for (const finger of DISTAL_FINGERS) {
        for (let i = 1; i < finger.length; i++) {
          cv.line(mask, points[finger[i - 1]], points[finger[i]], new cv.Scalar(0), width);
        }
      }
    }
    return mask;
  } catch (error) {
    mask.delete();
    throw error;
  }
}

function opticalFlow(cv, from, to, points, windowSize, levels) {
  const before = pointMat(cv, points);
  const after = new cv.Mat();
  const status = new cv.Mat();
  const errors = new cv.Mat();
  try {
    cv.calcOpticalFlowPyrLK(from, to, before, after, status, errors,
      new cv.Size(windowSize, windowSize), levels);
    return readPoints(after).map((point, i) => ({
      point, valid: status.data[i] !== 0, error: errors.data32F[i],
    }));
  } finally {
    before.delete();
    after.delete();
    status.delete();
    errors.delete();
  }
}

// A similarity fit does not let a small visible patch stretch the hidden neck.
function fitSimilarity(pairs) {
  const sampleStep = Math.max(1, Math.floor(pairs.length / 14));
  let best = [];
  for (let i = 0; i < pairs.length - 1; i += sampleStep) {
    const one = pairs[i];
    for (let j = i + 1; j < pairs.length; j += sampleStep) {
      const two = pairs[j];
      const px = two.before.x - one.before.x;
      const py = two.before.y - one.before.y;
      const d = px * px + py * py;
      if (d < 36) continue;
      const qx = two.after.x - one.after.x;
      const qy = two.after.y - one.after.y;
      const a = (px * qx + py * qy) / d;
      const b = (px * qy - py * qx) / d;
      if (Math.hypot(a, b) < 0.85 || Math.hypot(a, b) > 1.18) continue;
      const tx = one.after.x - a * one.before.x + b * one.before.y;
      const ty = one.after.y - b * one.before.x - a * one.before.y;
      const inliers = pairs.filter(({ before: p, after: q }) =>
        Math.hypot(a * p.x - b * p.y + tx - q.x, b * p.x + a * p.y + ty - q.y) <= 1.5);
      if (inliers.length > best.length) best = inliers;
      if (best.length === pairs.length) break;
    }
    if (best.length === pairs.length) break;
  }
  if (best.length < 6 || best.length / pairs.length < 0.8) return null;
  const mean = (name, axis) => best.reduce((sum, pair) => sum + pair[name][axis], 0) / best.length;
  const px = mean("before", "x"), py = mean("before", "y");
  const qx = mean("after", "x"), qy = mean("after", "y");
  let a = 0, b = 0, d = 0;
  for (const { before, after } of best) {
    const x = before.x - px, y = before.y - py;
    const u = after.x - qx, v = after.y - qy;
    a += x * u + y * v;
    b += x * v - y * u;
    d += x * x + y * y;
  }
  if (d < 1e-6) return null;
  a /= d;
  b /= d;
  if (Math.hypot(a, b) < 0.85 || Math.hypot(a, b) > 1.18) return null;
  return { matrix: [a, -b, qx - a * px + b * py, b, a, qy - b * px - a * py, 0, 0, 1], inliers: best };
}

export class NeckTracker {
  constructor(cv, imageData, corners, guitarOptions = {}) {
    this.cv = cv;
    this.guitarOptions = guitarOptions;
    this.referenceBoard = new Fretboard(corners, guitarOptions);
    this.reference = this.referenceBoard.corners;
    this.area = area(polygon(this.reference));
    if (Math.abs(this.area) < 300 || !this.reference.every((p) => inside(p, imageData.width, imageData.height))) {
      throw new Error("指板太小或部分超出畫面，請讓琴頸完整入鏡後重試。");
    }
    const poly = polygon(this.reference);
    this.edges = poly.map((p, i) => distance(p, poly[(i + 1) % 4]));
    this.featureArea = this.areaAt(this.referenceBoard.farFret + 2, 1.5);
    if (!convexQuad(this.featureArea)) this.featureArea = poly;
    this.playingArea = this.areaAt(Math.min(this.referenceBoard.farFret, 3));
    this.lostFrames = 0;
    this.outOfView = false;
    this.frameCount = 0;
    this.similarityFrames = 0;
    this.disposed = false;
    const gray = grayFrame(cv, imageData);
    this.latest = { gray };
    try {
      const points = this.flowPoints(gray, this.featureArea);
      if (points.length < MIN_POINTS || !this.wellSpread(points)) {
        throw new Error("指板特徵太少，請移開按弦手、讓品絲清楚入鏡後再校正。");
      }
      this.latest = { gray, corners: this.reference, src: points, dst: points, full: true };
      this.anchor = this.latest;
      this.prepareRelocalization(gray);
    } catch (error) {
      this.dispose();
      throw error;
    }
  }

  areaAt(fret, margin = 0) {
    const board = this.referenceBoard;
    const u = fretDistance(fret, board.scaleMm);
    return [{ x: 0, y: -margin }, { x: u, y: board.stringV(6, u) - margin },
      { x: u, y: board.stringV(1, u) + margin }, { x: 0, y: board.spanNutMm + margin }]
      .map((point) => project(board.toImage, point));
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    for (const gray of new Set([this.latest?.gray, this.anchor?.gray])) gray?.delete();
    this.referenceFeatures?.descriptors.delete();
    this.orb?.delete();
    this.matcher?.delete();
    this.latest = null;
    this.anchor = null;
    this.referenceFeatures = null;
  }

  update(imageData, handPoints = []) {
    if (this.disposed) return null;
    const gray = grayFrame(this.cv, imageData);
    let handMask, keep = false;
    try {
      handMask = handVisibility(this.cv, gray, handPoints);
      this.outOfView = false;
      this.frameCount++;
      const nearby = this.follow(this.latest, gray, handMask, 15, 1, true);
      let pose = nearby;
      if (!pose && !this.outOfView) {
        pose = this.follow(this.latest, gray, handMask, 25, 3, true);
      }
      if (!pose && this.anchor !== this.latest) pose = this.follow(this.anchor, gray, handMask, 25, 3, false);
      let anchored = false;
      if ((!nearby && (pose || this.lostFrames % 3 === 0)) || this.frameCount % 16 === 0) {
        const match = this.relocalize(gray, handMask);
        if (match && (!nearby || match.corners.every((p, i) => distance(p, nearby.corners[i]) < 9))) {
          pose = match;
          anchored = true;
        }
      }
      // A deep search can lock onto the adjacent fret after a jump. Do not accept a
      // large change from the last pose unless reference descriptors corroborate it.
      const maxUnanchoredJump = Math.max(12, Math.min(24, (this.edges[0] + this.edges[2]) * 0.04));
      if (pose && !nearby && !anchored &&
          pose.corners.some((p, i) => distance(p, this.latest.corners[i]) > maxUnanchoredJump)) {
        pose = null;
      }
      if (!pose) {
        this.lostFrames++;
        return null;
      }
      if (pose.full && pose.src.length < 32) {
        const transform = homography(this.reference, pose.corners);
        const newPoints = this.flowPoints(gray, this.featureArea.map((p) => project(transform, p)), handMask);
        if (newPoints.length > pose.src.length) {
          const inverse = homography(pose.corners, this.reference);
          pose.src = newPoints.map((point) => project(inverse, point));
          pose.dst = newPoints;
        }
      }
      const board = new Fretboard(pose.corners, this.guitarOptions);
      const previous = new Set([this.latest.gray, this.anchor.gray]);
      this.latest = { gray, ...pose };
      if (pose.full) this.anchor = this.latest;
      previous.delete(this.anchor.gray);
      for (const old of previous) old.delete();
      keep = true;
      this.lostFrames = 0;
      this.outOfView = false;
      this.similarityFrames = pose.full ? 0 : this.similarityFrames + 1;
      return board;
    } finally {
      handMask?.delete();
      if (!keep) gray.delete();
    }
  }

  featureMask(gray, points, handMask) {
    const cv = this.cv;
    const mask = new cv.Mat(gray.rows, gray.cols, cv.CV_8UC1, new cv.Scalar(points ? 0 : 255));
    try {
      if (points) fillPolygon(cv, mask, points, 255);
      if (handMask) cv.bitwise_and(mask, handMask, mask);
      return mask;
    } catch (error) {
      mask.delete();
      throw error;
    }
  }

  flowPoints(gray, polygon, handMask = null) {
    const mask = this.featureMask(gray, polygon, handMask);
    const result = new this.cv.Mat();
    try {
      this.cv.goodFeaturesToTrack(gray, result, 180, 0.008, 4, mask);
      return readPoints(result);
    } finally {
      result.delete();
      mask.delete();
    }
  }

  wellSpread(points, similarity = false) {
    if (!points.length) return false;
    const world = points.map((p) => project(this.referenceBoard.toWorld, p));
    const xs = world.map((p) => p.x), ys = world.map((p) => p.y);
    return Math.max(...xs) - Math.min(...xs) >= (similarity ? 32 : 60)
      && (similarity || Math.max(...ys) - Math.min(...ys) >= this.referenceBoard.spanNutMm * 0.35);
  }

  follow(state, gray, handMask, windowSize, levels, allowSimilarity) {
    if (state.gray.rows !== gray.rows || state.gray.cols !== gray.cols) return null;
    const expected = state.dst.filter((point) => visible(point, gray, handMask)).length;
    const forward = opticalFlow(this.cv, state.gray, gray, state.dst, windowSize, levels);
    const pairs = forward.flatMap(({ point, valid, error }, i) =>
      valid && error < 22 && visible(point, gray, handMask)
        ? [{ ref: state.src[i], before: state.dst[i], after: point }] : []);
    if (pairs.length < 6) return null;
    const reverse = opticalFlow(this.cv, gray, state.gray, pairs.map((p) => p.after), windowSize, levels);
    const accepted = pairs.filter(({ before }, i) => reverse[i]?.valid && distance(reverse[i].point, before) < 1.2);
    const pose = this.fitPose(accepted.map((p) => p.ref), accepted.map((p) => p.after), gray);
    if (pose && pose.src.length >= expected * 0.26) return pose;
    if (pose || this.outOfView || !allowSimilarity || accepted.length < 6 || this.similarityFrames >= 12) return null;
    const fit = fitSimilarity(accepted);
    if (!fit || fit.inliers.length < expected * 0.26 || !this.wellSpread(fit.inliers.map((p) => p.ref), true)) return null;
    const moved = state.corners.map((point) => project(fit.matrix, point));
    if (!validNeckQuad(moved)) return null;
    const corners = this.checkedCorners(homography(this.reference, moved), gray);
    return corners
      ? { corners, src: fit.inliers.map((p) => p.ref), dst: fit.inliers.map((p) => p.after), full: false }
      : null;
  }

  fitPose(src, dst, gray) {
    if (src.length < MIN_POINTS) return null;
    const cv = this.cv;
    const source = pointMat(cv, src), destination = pointMat(cv, dst), mask = new cv.Mat();
    let matrix;
    try {
      matrix = cv.findHomography(source, destination, cv.RANSAC, 2.5, mask);
      if (matrix.empty()) return null;
      const inliers = src.map((_, i) => i).filter((i) => mask.data[i] === 1);
      const references = inliers.map((i) => src[i]);
      if (inliers.length < MIN_POINTS || inliers.length / src.length < 0.55 || !this.wellSpread(references)) return null;
      const values = matrix.type() === cv.CV_64F ? matrix.data64F : matrix.data32F;
      const corners = this.checkedCorners(values, gray);
      return corners ? { corners, src: references, dst: inliers.map((i) => dst[i]), full: true } : null;
    } finally {
      source.delete();
      destination.delete();
      mask.delete();
      matrix?.delete();
    }
  }

  checkedCorners(transform = IDENTITY, gray) {
    const corners = this.reference.map((p) => project(transform, p));
    const poly = polygon(corners);
    if (!validNeckQuad(corners)) return null;
    const ratio = area(poly) / this.area;
    if (ratio < 0.5 || ratio > 2 || poly.some((p, i) => {
      const edge = distance(p, poly[(i + 1) % 4]) / this.edges[i];
      return edge < 0.55 || edge > 1.8;
    })) return null;
    if (!this.playingArea.every((p) => inside(project(transform, p), gray.cols, gray.rows))) {
      this.outOfView = true;
      return null;
    }
    return corners;
  }

  prepareRelocalization(gray) {
    const cv = this.cv;
    if (!cv.ORB || !cv.BFMatcher || !cv.KeyPointVector || !cv.DMatchVectorVector) return;
    try {
      this.orb = typeof cv.ORB.create === "function" ? cv.ORB.create() : new cv.ORB();
      this.orb.setMaxFeatures?.(900);
      this.orb.setEdgeThreshold?.(12);
      this.orb.setFastThreshold?.(10);
      this.matcher = typeof cv.BFMatcher.create === "function"
        ? cv.BFMatcher.create(cv.NORM_HAMMING, false) : new cv.BFMatcher(cv.NORM_HAMMING, false);
      this.referenceFeatures = this.orbFeatures(gray, this.featureArea);
    } catch {
      // This browser build can still track and recover against the last full optical-flow anchor.
      this.orb?.delete();
      this.matcher?.delete();
      this.orb = null;
      this.matcher = null;
    }
  }

  orbFeatures(gray, roi = null, handMask = null) {
    const cv = this.cv;
    const mask = this.featureMask(gray, roi, handMask);
    const keys = new cv.KeyPointVector();
    const descriptors = new cv.Mat();
    try {
      this.orb.detectAndCompute(gray, mask, keys, descriptors);
      const points = Array.from({ length: keys.size() }, (_, i) => {
        const { x, y } = keys.get(i).pt;
        return { x, y };
      });
      return { points, descriptors };
    } catch (error) {
      descriptors.delete();
      throw error;
    } finally {
      keys.delete();
      mask.delete();
    }
  }

  relocalize(gray, handMask) {
    if (!this.referenceFeatures || this.referenceFeatures.points.length < MIN_POINTS) return null;
    const cv = this.cv;
    const positions = this.latest.corners;
    const x = positions.map((p) => p.x), y = positions.map((p) => p.y);
    const padding = Math.max(20, Math.max(Math.max(...x) - Math.min(...x), Math.max(...y) - Math.min(...y)) * 0.35);
    const left = Math.min(...x) - padding, right = Math.max(...x) + padding;
    const top = Math.min(...y) - padding, bottom = Math.max(...y) + padding;
    const roi = this.lostFrames >= 5 ? null
      : [{ x: left, y: top }, { x: right, y: top }, { x: right, y: bottom }, { x: left, y: bottom }];
    const current = this.orbFeatures(gray, roi, handMask);
    const groups = new cv.DMatchVectorVector();
    try {
      if (current.points.length < MIN_POINTS) return null;
      this.matcher.knnMatch(this.referenceFeatures.descriptors, current.descriptors, groups, 2);
      const unique = new Map();
      for (let i = 0; i < groups.size(); i++) {
        const pair = groups.get(i);
        try {
          if (pair.size() !== 2) continue;
          const candidate = pair.get(0);
          const prev = unique.get(candidate.trainIdx);
          if (candidate.distance < 0.75 * pair.get(1).distance && (!prev || candidate.distance < prev.distance)) {
            unique.set(candidate.trainIdx, { queryIdx: candidate.queryIdx, trainIdx: candidate.trainIdx, distance: candidate.distance });
          }
        } finally {
          pair.delete();
        }
      }
      const matches = [...unique.values()];
      return this.fitPose(matches.map((m) => this.referenceFeatures.points[m.queryIdx]),
        matches.map((m) => current.points[m.trainIdx]), gray);
    } finally {
      current.descriptors.delete();
      groups.delete();
    }
  }
}
