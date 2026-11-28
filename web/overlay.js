const FONT = '"FretCoach Huninn", "Microsoft JhengHei", sans-serif';
const ACCENT = "#ffe460";
const STRING = "#7be0de";
const LIGHT = "#f8f8f2";
const INK = "#191b20";
const FINGER_NUMBER = {index: 1, middle: 2, ring: 3, pinky: 4};

function line(ctx, a, b, color, width = 1) {
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
}

function circle(ctx, point, radius, fill, stroke) {
    ctx.beginPath();
    ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke) {
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = stroke;
        ctx.stroke();
    }
}

function label(ctx, value, point, color, size, outline = true) {
    const padding = size * 0.65;
    const x = Math.max(padding, Math.min(ctx.canvas.width - padding, point.x));
    const y = Math.max(padding, Math.min(ctx.canvas.height - padding, point.y));
    ctx.font = `${size}px ${FONT}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    if (outline) {
        ctx.strokeStyle = INK;
        ctx.lineWidth = 2;
        ctx.strokeText(String(value), x, y);
    }
    ctx.fillStyle = color;
    ctx.fillText(String(value), x, y);
}

export function drawCalibration(ctx, corners) {
    ctx.save();
    for (const [index, point] of corners.entries()) {
        circle(ctx, point, 8, ACCENT, INK);
        label(ctx, index + 1, {x: point.x + 15, y: point.y - 14}, ACCENT, 16);
    }
    ctx.restore();
}

export function drawFretboard(ctx, board, chord, sweep, fingerMatches) {
    ctx.save();
    ctx.lineCap = "round";
    for (let fret = 0; fret <= 5; fret++) {
        const top = board.point(6, fret);
        const bottom = board.point(1, fret);
        line(ctx, top, bottom, ACCENT, fret === 0 ? 3 : 1.4);
        if (fret > 0 && top.x >= 0 && top.x < ctx.canvas.width && top.y >= 0 && top.y < ctx.canvas.height) {
            label(ctx, fret, {x: top.x, y: top.y - 14}, ACCENT, 17);
        }
    }
    for (let string = 6; string >= 1; string--) {
        const nut = board.point(string, 0);
        const end = board.point(string, 5);
        line(ctx, nut, end, STRING, 1.3);
        if (nut.x >= 0 && nut.x < ctx.canvas.width && nut.y >= 0 && nut.y < ctx.canvas.height) {
            const length = Math.hypot(nut.x - end.x, nut.y - end.y) || 1;
            label(ctx, string, {
                x: nut.x + (nut.x - end.x) * 15 / length,
                y: nut.y + (nut.y - end.y) * 15 / length,
            }, STRING, 13);
        }
    }
    const strings = [...chord.shape].flatMap((state, index) => state === "x" ? [] : [6 - index]);
    if (sweep?.[0] === "↑") {
        strings.reverse();
    }
    const active = sweep ? Math.min(strings.length - 1, Math.floor(sweep[1] * strings.length)) : -1;
    for (const [index, string] of strings.entries()) {
        const start = board.point(string, 1, 0.10);
        const end = board.point(string, 1, 0.53);
        const bright = index === active;
        if (bright) {
            line(ctx, start, end, INK, 6);
        }
        line(ctx, start, end, bright ? ACCENT : index < active ? "#ddc446" : "#bda638", bright ? 4 : 2);
    }
    for (const [finger, [string, fret]] of Object.entries(chord.fingers)) {
        const target = board.point(string, fret, 0.7);
        const match = fingerMatches[finger];
        circle(ctx, target, 8, "#181a2299", match?.correct ? ACCENT : LIGHT);
        label(ctx, FINGER_NUMBER[finger], target, match?.correct ? ACCENT : LIGHT, 13, false);
        if (match?.showError) {
            const tip = board.imagePoint(match.u, match.v);
            if (!Number.isFinite(tip.x) || !Number.isFinite(tip.y)) continue;
            const red = "#ff8e86";
            line(ctx, tip, target, red, 1.3);
            const angle = Math.atan2(target.y - tip.y, target.x - tip.x);
            for (const wing of [angle - 0.5, angle + 0.5]) {
                line(ctx, target, {x: target.x - 6 * Math.cos(wing), y: target.y - 6 * Math.sin(wing)}, red, 1.3);
            }
            line(ctx, {x: tip.x - 4, y: tip.y - 4}, {x: tip.x + 4, y: tip.y + 4}, red, 2);
            line(ctx, {x: tip.x - 4, y: tip.y + 4}, {x: tip.x + 4, y: tip.y - 4}, red, 2);
        }
    }
    ctx.restore();
}

export function drawChordDiagram(canvas, chord, current) {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!chord) {
        return;
    }
    const dx = (canvas.width - 22) / 5;
    const dy = (canvas.height - 28) / 3;
    const chordColor = current ? ACCENT : LIGHT;
    ctx.save();
    for (const [index, state] of [...chord.shape].entries()) {
        const x = 11 + index * dx;
        if (state === "x") {
            label(ctx, "×", {x, y: 9}, LIGHT, 13, false);
        } else if (state === "0") {
            circle(ctx, {x, y: 9}, 2.5, "transparent", LIGHT);
        }
        line(ctx, {x, y: 19}, {x, y: 19 + dy * 3}, "#d4dce18a");
    }
    for (let fret = 0; fret <= 3; fret++) {
        const y = 19 + fret * dy;
        line(ctx, {x: 11, y}, {x: canvas.width - 11, y}, LIGHT, fret === 0 ? 2 : 1);
    }
    for (const [finger, [string, fret]] of Object.entries(chord.fingers)) {
        const point = {x: 11 + (6 - string) * dx, y: 19 + (fret - 0.5) * dy};
        circle(ctx, point, 6.5, chordColor);
        label(ctx, FINGER_NUMBER[finger], point, INK, 11, false);
    }
    ctx.restore();
}
