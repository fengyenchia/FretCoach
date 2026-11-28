import {copyFile, mkdir, stat, writeFile} from "node:fs/promises";
import {dirname, join} from "node:path";
import {fileURLToPath} from "node:url";

const root = fileURLToPath(new URL(".", import.meta.url));
const demo = join(root, "..", "demo");
const dist = join(root, "dist");
const pyodide = "https://cdn.jsdelivr.net/pyodide/v0.28.3/full/";
const sourceFiles = ["index.html", "styles.css", "main.js", "camera.js", "overlay.js", "practice.js", "neck-tracker.js"];
const dataFiles = [
    ["finger_judgment.py", "finger_judgment.py"],
    ["scores/xiao-shou-la-da-shou.json", "xiao-shou-la-da-shou.json"],
    ["fonts/jf-openhuninn-2.1.ttf", "jf-openhuninn-2.1.ttf"],
    ["fonts/OFL-jf-open-huninn.txt", "OFL-jf-open-huninn.txt"],
];
const vendors = [
    ["vendor/opencv.js", "https://docs.opencv.org/4.13.0/opencv.js"],
    ["vendor/OpenCV-LICENSE.txt", "https://raw.githubusercontent.com/opencv/opencv/4.13.0/LICENSE"],
    ["vendor/mediapipe/vision_bundle.mjs", "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs"],
    ["vendor/mediapipe/wasm/vision_wasm_internal.js", "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm/vision_wasm_internal.js"],
    ["vendor/mediapipe/wasm/vision_wasm_internal.wasm", "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm/vision_wasm_internal.wasm"],
    ["vendor/mediapipe/wasm/vision_wasm_nosimd_internal.js", "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm/vision_wasm_nosimd_internal.js"],
    ["vendor/mediapipe/wasm/vision_wasm_nosimd_internal.wasm", "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm/vision_wasm_nosimd_internal.wasm"],
    ["vendor/mediapipe/LICENSE.txt", "https://raw.githubusercontent.com/google-ai-edge/mediapipe/v0.10.21/LICENSE"],
    ...["pyodide.mjs", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]
        .map((file) => [`vendor/pyodide/${file}`, pyodide + file]),
    ["vendor/pyodide/LICENSE", "https://raw.githubusercontent.com/pyodide/pyodide/0.28.3/LICENSE"],
];

async function hasFile(path) {
    try {
        return (await stat(path)).size > 0;
    } catch (error) {
        if (error.code !== "ENOENT") throw error;
        return false;
    }
}

async function copy(source, target) {
    await mkdir(dirname(target), {recursive: true});
    await copyFile(source, target);
}

async function download(url, path) {
    if (await hasFile(path)) return;
    console.log(`Downloading ${url}`);
    const response = await fetch(url, {signal: AbortSignal.timeout(60000)});
    if (!response.ok) throw new Error(`Download failed (${response.status}): ${url}`);
    const contents = Buffer.from(await response.arrayBuffer());
    if (!contents.length) throw new Error(`Empty download: ${url}`);
    await mkdir(dirname(path), {recursive: true});
    await writeFile(path, contents);
}

for (const entry of sourceFiles) {
    await copy(join(root, entry), join(dist, entry));
}
for (const [source, target] of dataFiles) {
    await copy(join(demo, source), join(dist, "assets", target));
}
for (const [path, url] of vendors) {
    await download(url, join(root, path));
    await copy(join(root, path), join(dist, path));
}
let model = join(demo, "models", "hand_landmarker.task");
if (!(await hasFile(model))) {
    model = join(root, "vendor", "hand_landmarker.task");
    await download(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        model,
    );
}
await copy(model, join(dist, "assets", "hand_landmarker.task"));
console.log(`Built FretCoach in ${dist}`);
