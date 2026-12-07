(() => {
  const $ = (id) => document.getElementById(id);
  const file = $("file"), dz = $("dropzone"), runBtn = $("runBtn"), resetBtn = $("resetBtn"), reportBtn = $("reportBtn");
  const frames = { input: $("frameInput"), result: $("frameResult"), heat: $("frameHeat") };
  const placeholders = {};
  Object.entries(frames).forEach(([k, el]) => (placeholders[k] = el.innerHTML));
  let current = null, last = null;

  const toast = (msg) => {
    const t = $("toast"); t.textContent = msg; t.classList.add("show");
    clearTimeout(toast.id); toast.id = setTimeout(() => t.classList.remove("show"), 4500);
  };

  /* ---------- file selection / drag & drop ---------- */
  const pick = (f) => {
    if (!f) return;
    if (!/^image\/(png|jpe?g|webp)$/.test(f.type)) return toast("Upload a PNG, JPG, JPEG or WEBP image.");
    current = f; last = null;
    $("fname").textContent = f.name;
    frames.input.innerHTML = `<img alt="Input">`;
    frames.input.firstChild.src = URL.createObjectURL(f);
    frames.result.innerHTML = placeholders.result; frames.heat.innerHTML = placeholders.heat;
    setIdle(); runBtn.disabled = false;
  };
  file.addEventListener("change", (e) => pick(e.target.files[0]));
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", (e) => pick(e.dataTransfer.files[0]));

  /* ---------- result panel ---------- */
  const badge = $("badge");
  function setIdle() {
    badge.className = "badge idle"; badge.innerHTML = `<svg class="ico"><use href="#i-info"/></svg><span>Waiting</span>`;
    $("rType").textContent = $("rConf").textContent = $("rScore").textContent = "—";
    $("resultCard").className = "result card c-neutral"; reportBtn.disabled = true;
  }
  function showResult(r) {
    const bad = r.defective;
    badge.className = "badge " + (bad ? "bad" : "good");
    badge.innerHTML = `<svg class="ico"><use href="#i-${bad ? "alert" : "check"}"/></svg><span>${bad ? "Defective" : "Good"}</span>`;
    $("rType").textContent = bad ? r.defect_type : "—";
    $("rConf").textContent = `${r.confidence.toFixed(2)} (${Math.round(r.confidence * 100)}%)`;
    $("rScore").textContent = r.anomaly_score.toFixed(3);
    $("resultCard").className = "result card " + (bad ? "c-bad" : "c-good");
    reportBtn.disabled = false;

    frames.result.innerHTML = `<img alt="Detection result" src="${r.images.original}">`;
    if (bad && r.bbox) {
      const [x, y, w, h] = r.bbox.map((v) => (v * 100).toFixed(2));
      frames.result.insertAdjacentHTML("beforeend",
        `<div class="bbox${+x > 45 ? " flip" : ""}" style="left:${x}%;top:${y}%;width:${w}%;height:${h}%"><span>Defect (${r.confidence.toFixed(2)})</span></div>`);
    } else if (!bad) {
      frames.result.insertAdjacentHTML("beforeend",
        `<div class="okmark"><svg class="ico"><use href="#i-check"/></svg>Good (${r.confidence.toFixed(2)})</div>`);
    }
    frames.heat.innerHTML = `<img alt="Anomaly heatmap" src="${r.images.overlay}">`;
  }

  /* ---------- run detection ---------- */
  runBtn.addEventListener("click", async () => {
    if (!current) return toast("Choose an image first.");
    runBtn.disabled = true; Object.values(frames).forEach((f) => f.classList.add("scanning"));
    const fd = new FormData(); fd.append("image", current);
    try {
      const res = await fetch("/api/predict", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Detection failed.");
      last = data; showResult(data); addHistory(data.entry);
    } catch (err) { toast(err.message); }
    finally { Object.values(frames).forEach((f) => f.classList.remove("scanning")); runBtn.disabled = false; }
  });

  resetBtn.addEventListener("click", () => {
    current = last = null; file.value = ""; $("fname").textContent = "";
    Object.entries(frames).forEach(([k, el]) => (el.innerHTML = placeholders[k]));
    setIdle(); runBtn.disabled = true;
  });

  /* ---------- history table ---------- */
  let items = (window.__HISTORY__ || []).slice();
  function renderHistory() {
    const body = $("histBody");
    if (!items.length) { body.innerHTML = `<tr><td colspan="6" class="empty">No inspections yet - upload an image and run detection.</td></tr>`; return; }
    body.innerHTML = items.slice(0, 4).map((h, i) => `<tr>
      <td>${i + 1}</td><td><img src="${h.thumb}" alt=""></td>
      <td><span class="pill ${h.defective ? "bad" : "good"}">${h.defective ? "Defective" : "Good"}</span></td>
      <td>${h.defective ? h.defect_type : "-"}</td><td>${Number(h.confidence).toFixed(2)}</td><td>${h.time}</td></tr>`).join("");
  }
  function addHistory(e) { items.unshift(e); renderHistory(); }
  renderHistory();

  /* ---------- report download ---------- */
  reportBtn.addEventListener("click", () => {
    if (!last) return;
    const r = last, abs = (p) => location.origin + p;
    const html = `<!doctype html><meta charset="utf-8"><title>Inspection Report</title>
<style>body{font-family:Arial,sans-serif;max-width:860px;margin:30px auto;color:#111}h1{border-bottom:3px solid #6d28d9;padding-bottom:8px}
.v{display:inline-block;padding:6px 16px;border-radius:6px;font-weight:700;color:#fff;background:${r.defective ? "#e11d48" : "#16a34a"}}
table{border-collapse:collapse;margin:14px 0}td{border:1px solid #ccc;padding:7px 14px}img{width:31%;border:1px solid #ccc}</style>
<h1>Industrial Defect Inspection Report</h1><p>Generated: ${new Date().toLocaleString()}<br>File: ${r.filename}</p>
<p><span class="v">${r.defective ? "DEFECTIVE" : "GOOD"}</span></p>
<table><tr><td>Defect type (estimated)</td><td>${r.defective ? r.defect_type : "-"}</td></tr>
<tr><td>Confidence</td><td>${r.confidence.toFixed(3)}</td></tr><tr><td>Anomaly score (0-1)</td><td>${r.anomaly_score.toFixed(3)}</td></tr>
<tr><td>Raw reconstruction score / threshold</td><td>${r.raw_score.toFixed(5)} / ${r.threshold.toFixed(5)}</td></tr></table>
<img src="${abs(r.images.original)}"> <img src="${abs(r.images.overlay)}">
<p style="color:#666;font-size:12px">Educational anomaly-detection prototype - not a certified quality-control decision.</p>`;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([html], { type: "text/html" }));
    a.download = `inspection_report_${r.id.slice(0, 8)}.html`; a.click();
  });

  /* ---------- navigation highlight + theme ---------- */
  const links = [...document.querySelectorAll("[data-s]")];
  const secs = ["home", "detection", "analytics", "history", "about"].map((id) => $(id));
  const io = new IntersectionObserver((es) => es.forEach((e) => {
    if (e.isIntersecting) links.forEach((l) => l.classList.toggle("active", l.dataset.s === e.target.id));
  }), { rootMargin: "-35% 0px -55% 0px" });
  secs.forEach((s) => s && io.observe(s));
  $("modelDetails").addEventListener("click", (e) => { e.preventDefault(); $("about").scrollIntoView({ behavior: "smooth", block: "center" }); });

  const root = document.documentElement, themeBtn = $("theme");
  const apply = (t) => { root.dataset.theme = t; themeBtn.innerHTML = `<svg class="ico"><use href="#i-${t === "dark" ? "sun" : "moon"}"/></svg>`; };
  try { apply(localStorage.getItem("theme") || "dark"); } catch { apply("dark"); }
  themeBtn.addEventListener("click", () => {
    const t = root.dataset.theme === "dark" ? "light" : "dark"; apply(t);
    try { localStorage.setItem("theme", t); } catch {}
  });
})();
