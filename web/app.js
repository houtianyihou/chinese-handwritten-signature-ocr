"use strict";

const $ = (id) => document.getElementById(id);
const canvas = $("ink");
const ctx = canvas.getContext("2d");
const query = new URLSearchParams(location.search);
const source = query.get("source");
const reference = query.get("reference");
let mode = "upload";
let upload = null;
let previewUrl = null;
let pen = null;
let hasInk = false;
let busy = false;
let revision = 0;

if (source === "public") {
  document.querySelector(".intro").textContent = "公开样本演示 · CASIA-HWDB 官方测试集手写文本行";
}
if (source === "msds") document.querySelector(".intro").textContent = "公开签名演示 · MSDS 论文图例";
if (source === "personal") {
  document.querySelector(".intro").textContent = "本人签名演示 · 使用本人提供的手写签名图像";
}

function feedback(message = "") {
  $("error").textContent = message;
  $("error").hidden = !message;
}
function controls() {
  const ready = mode === "draw" ? hasInk : Boolean(upload);
  $("recognize").disabled = busy || !ready;
  $("state").textContent = busy ? "推理中" : ready ? "已载入" : "等待输入";
}
function invalidate() {
  revision += 1;
  busy = false;
  $("prediction").textContent = "等待识别";
  $("prediction").classList.add("waiting");
  $("elapsed").textContent = "—";
  $("reference").hidden = true;
  $("candidatePanel").hidden = true;
  $("tracePanel").hidden = true;
  feedback();
  controls();
}
function renderMode() {
  const draw = mode === "draw";
  $("uploadTab").setAttribute("aria-pressed", String(!draw));
  $("drawTab").setAttribute("aria-pressed", String(draw));
  $("empty").hidden = draw || Boolean(upload);
  $("preview").hidden = draw || !upload;
  $("replace").hidden = draw || !upload;
  $("ink").hidden = !draw;
  $("drawHint").hidden = !draw || hasInk;
  $("clear").hidden = !draw;
  $("paper").classList.toggle("loaded", draw || Boolean(upload));
  $("sourceName").textContent = draw ? "手写画板" : upload?.name || "尚未选择图片";
  invalidate();
}
function clearInk() {
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.round(rect.width * 2));
  canvas.height = Math.max(1, Math.round(rect.height * 2));
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = ctx.fillStyle = "#171b18";
  ctx.lineWidth = 7;
  ctx.lineCap = ctx.lineJoin = "round";
  hasInk = false;
  pen = null;
  $("drawHint").hidden = false;
  invalidate();
}
$("uploadTab").onclick = () => { mode = "upload"; renderMode(); };
$("drawTab").onclick = () => {
  mode = "draw";
  renderMode();
  if (!hasInk) clearInk();
};
$("clear").onclick = clearInk;
$("file").onchange = async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  if (file.size > 8 * 1024 * 1024) {
    feedback("图像需要在 8 MiB 以内。");
    return;
  }
  const url = URL.createObjectURL(file);
  const check = new Image();
  check.src = url;
  const current = ++revision;
  try {
    await check.decode();
  } catch {
    URL.revokeObjectURL(url);
    if (current === revision) {
      busy = false;
      controls();
      feedback("浏览器无法显示该图像，请选择 PNG、JPEG、WebP 或 BMP。");
    }
    return;
  }
  if (current !== revision) { URL.revokeObjectURL(url); return; }
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = url;
  upload = file;
  mode = "upload";
  $("preview").src = url;
  renderMode();
};
function point(event) {
  const rect = canvas.getBoundingClientRect();
  return [(event.clientX - rect.left) * canvas.width / rect.width,
          (event.clientY - rect.top) * canvas.height / rect.height];
}
canvas.onpointerdown = (event) => {
  if (pen !== null || event.button !== 0) return;
  pen = event.pointerId;
  canvas.setPointerCapture(pen);
  hasInk = true;
  $("drawHint").hidden = true;
  invalidate();
  const [x, y] = point(event);
  ctx.beginPath();
  ctx.arc(x, y, ctx.lineWidth / 2, 0, 2 * Math.PI);
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(x, y);
};
canvas.onpointermove = (event) => {
  if (pen !== event.pointerId) return;
  ctx.lineTo(...point(event));
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(...point(event));
};
canvas.onlostpointercapture = () => { pen = null; };
$("recognize").onclick = async () => {
  const current = revision;
  busy = true;
  feedback();
  controls();
  $("prediction").textContent = "正在识别…";
  $("prediction").classList.add("waiting");
  $("reference").hidden = true;
  $("candidatePanel").hidden = true;
  $("tracePanel").hidden = true;
  $("elapsed").textContent = "—";
  try {
    const body = mode === "draw" ? await new Promise((resolve) => canvas.toBlob(resolve, "image/png")) : upload;
    const headers = {"X-Signature-OCR": "1", "X-OCR-Mode": $("ocrMode").value || "legacy"};
    const algo = $("ocrAlgorithm").value;
    if (algo && algo !== "original") headers["X-OCR-Decode"] = algo;
    if (algo === "best_of_n") headers["X-OCR-Num-Candidates"] = $("ocrPool").value;
    const response = await fetch("/api/recognize", {
      method: "POST", headers, body,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "推理失败，请重试。");
    if (current !== revision) return;
    busy = false;
    controls();
    $("prediction").textContent = result.text || "（未识别出字符）";
    $("prediction").classList.remove("waiting");
    $("elapsed").textContent = result.elapsed_ms + " ms";
    $("state").textContent = "已完成";
    const candidates = (result.candidates || []).slice(0, 3);
    const list = $("candidateList");
    list.replaceChildren();
    for (const candidate of candidates) {
      const line = document.createElement("li");
      const text = document.createElement("span");
      text.textContent = candidate.text || "（空串）";
      const score = document.createElement("span");
      score.className = "candidate-score";
      score.textContent = candidate.score.toFixed(3);
      line.append(text, score);
      list.append(line);
    }
    $("candidatePanel").hidden = !candidates.length;
    const trace = algo === "progressive" ? (result.trace || []) : [];
    const traceList = $("traceList");
    traceList.replaceChildren();
    for (const step of trace) {
      const item = document.createElement("li");
      item.textContent = (step.step === 1 ? "首字" : "第 " + step.step + " 字") + "　" + step.prefixes.join("、");
      traceList.append(item);
    }
    $("tracePanel").hidden = !trace.length;
    if (reference && ["public","msds"].includes(source)) {
      $("referenceText").textContent = reference;
      $("reference").hidden = false;
    }
  } catch (error) {
    if (current !== revision) return;
    busy = false;
    controls();
    $("prediction").textContent = "等待重试";
    feedback(error.message);
  }
};
fetch("/api/status").then(r => r.json()).then(status => {
  const modeSelect = $("ocrMode");
  const labels = {legacy:"原模型", general:"通用文字", signature:"签名优化"};
  for (const name of (status.modes || ["legacy"])) {
    const option = new Option(labels[name] || name, name);
    modeSelect.add(option);
  }
  modeSelect.value = status.default_mode || "legacy";
  modeSelect.onchange = invalidate;
  $("modeLabel").hidden = modeSelect.options.length < 2;
  const algos = $("ocrAlgorithm");
  const names = {greedy: "Greedy Search", beam: "Beam Search", progressive: "Progressive（渐进单字组合）", best_of_n: "Best-of-N"};
  if (status.decoders?.length) {
    if (!status.default_decode) algos.add(new Option("原模型解码", "original"));
    for (const name of status.decoders) algos.add(new Option(names[name] || name, name));
    algos.value = status.default_decode || "original";
    const pool = $("ocrPool");
    if (status.allowed_n) pool.replaceChildren(...status.allowed_n.map(n => new Option(n,n)));
    const defaultN = String(status.default_n || 16);
    if (!Array.from(pool.options).some(option => option.value === defaultN)) pool.add(new Option(defaultN, defaultN));
    pool.value = defaultN;
    $("algoLabel").hidden = false;
    const showPool = () => {
      $("poolLabel").hidden = algos.value !== "best_of_n";
      const legacy = Array.from(modeSelect.options).find(opt => opt.value === "legacy");
      if (legacy) {
        legacy.disabled = algos.value !== "original";
        if (legacy.disabled && modeSelect.value === "legacy") modeSelect.value = "general";
      }
    };
    algos.onchange = () => {
      if (algos.value === "original") modeSelect.value = status.default_mode;
      showPool();
      invalidate();
    };
    if (status.mode_defaults) modeSelect.onchange = () => {
      const [algorithm, n] = status.mode_defaults[modeSelect.value];
      algos.value = algorithm;
      pool.value = String(n || 16);
      showPool();
      invalidate();
    };
    pool.onchange = invalidate;
    showPool();
  }
  $("device").textContent = status.device + " · 模型就绪";
  $("device").classList.add("ready");
}).catch(() => { $("device").textContent = "模型连接失败"; });
