const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";

const LABELS = {
  capped_honey: "Capped honey",
  nectar: "Nectar",
  pollen: "Pollen",
  capped_brood: "Capped brood",
  open_brood: "Open brood (larvae)",
  empty: "Empty cells",
};
const ORDER = ["capped_honey", "nectar", "pollen", "capped_brood", "open_brood", "empty"];
const SPLIT = { Food: "#e8a317", Brood: "#8f5233", Empty: "#77776f" };

let current = null; // the analysis on screen
let requestId = 0;  // ignore answers to requests the user has moved on from

const pct = (v) => {
  if (v > 0 && v < 0.001) return "<0.1%";
  return (v * 100).toFixed(v > 0 && v < 0.1 ? 1 : 0) + "%";
};
const num = (v) => v.toLocaleString();

function setStatus(text) {
  const status = $("status");
  status.hidden = !text;
  status.replaceChildren();
  if (!text) return;
  const spinner = document.createElement("span");
  spinner.className = "spinner";
  const label = document.createElement("span");
  label.textContent = text;
  status.append(spinner, label);
}

function showError(text) {
  $("error").hidden = !text;
  $("error").textContent = text || "";
}

function row(dl, term, value) {
  const dt = document.createElement("dt");
  const dd = document.createElement("dd");
  dt.textContent = term;
  dd.textContent = value;
  dl.append(dt, dd);
}

function drawBoxes() {
  const svg = $("boxes");
  svg.replaceChildren();
  if (!current) return;
  const { width, height } = current.image;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const stroke = Math.max(width, height) / 600;

  if ($("show-bees").checked) {
    for (const d of current.detections) {
      if (d.label === "Queen") continue;
      const [x1, y1, x2, y2] = d.box;
      const r = document.createElementNS(SVG, "rect");
      r.setAttribute("x", x1); r.setAttribute("y", y1);
      r.setAttribute("width", x2 - x1); r.setAttribute("height", y2 - y1);
      r.setAttribute("fill", "none");
      r.setAttribute("stroke", d.label === "Drone" ? "#4db8ff" : "#ffd21f");
      r.setAttribute("stroke-width", stroke);
      svg.append(r);
    }
  }

  const q = current.queen;
  if (q.present && $("show-queen").checked) {
    const [x1, y1, x2, y2] = q.box;
    const r = document.createElementNS(SVG, "rect");
    r.setAttribute("x", x1); r.setAttribute("y", y1);
    r.setAttribute("width", x2 - x1); r.setAttribute("height", y2 - y1);
    r.setAttribute("fill", "none");
    r.setAttribute("stroke", "#e0245e");
    r.setAttribute("stroke-width", stroke * 3.5);
    r.setAttribute("rx", stroke * 2);
    svg.append(r);

    const size = Math.max(width, height) / 45;
    const text = document.createElementNS(SVG, "text");
    text.textContent = "Queen";
    text.setAttribute("font-size", size);
    text.setAttribute("font-weight", "700");
    text.setAttribute("font-family", "system-ui, sans-serif");
    text.setAttribute("fill", "#fff");
    const above = y1 > size * 1.6;
    const ty = above ? y1 - size * 0.55 : y2 + size * 1.2;
    const bg = document.createElementNS(SVG, "rect");
    bg.setAttribute("x", x1 - stroke * 1.75);
    bg.setAttribute("y", ty - size);
    bg.setAttribute("width", size * 3.9);
    bg.setAttribute("height", size * 1.35);
    bg.setAttribute("fill", "#e0245e");
    text.setAttribute("x", x1 + size * 0.25);
    text.setAttribute("y", ty);
    svg.append(bg, text);
  }
}

function render(result) {
  current = result;
  const b = result.bees;
  $("bee-total").textContent = b.clustered_estimate ? "About " + num(b.total_estimate) : num(b.total_estimate);
  const dl = $("bee-detail");
  dl.replaceChildren();
  row(dl, "Counted one by one", num(b.detected));
  if (b.drones) row(dl, "Of those, drones", num(b.drones));
  if (b.clustered_estimate) row(dl, "Estimated in tight clusters", num(b.clustered_estimate));
  $("cover").textContent = pct(b.coverage_of_image);
  $("cover-bar").style.width = Math.min(100, b.coverage_of_image * 100) + "%";
  const cover = $("cover-detail");
  cover.replaceChildren();
  row(cover, "Of the whole photo", pct(b.coverage_of_image));
  row(cover, "Of the comb in it", result.comb.comb_share_of_image > 0 ? pct(b.coverage_of_comb) : "–");

  const q = result.queen;
  $("queen-state").textContent = q.present ? "Found" : "Not found";
  $("queen-state").className = "big badge " + (q.present ? "found" : "missing");
  $("queen-note").textContent = q.present
    ? `Marked on the photo. Detector agreement ${Math.round(q.confidence * 100)}%.`
    : "No queen was seen in this photo. She may be hidden, on the other side, or missed by the detector.";

  const c = result.comb;
  const hasComb = c.visible_cells > 0;
  const parts = { Food: c.food_share, Brood: c.brood_share, Empty: c.empty_share };
  const split = $("split");
  const legend = $("split-legend");
  split.replaceChildren();
  legend.replaceChildren();
  const summary = [];
  for (const [name, share] of Object.entries(parts)) {
    const seg = document.createElement("span");
    seg.style.width = share * 100 + "%";
    seg.style.background = SPLIT[name];
    seg.className = name.toLowerCase();
    if (hasComb && share >= 0.12) seg.textContent = pct(share);
    split.append(seg);
    row(legend, name, hasComb ? pct(share) : "–");
    legend.lastChild.previousSibling.prepend(swatch(SPLIT[name]));
    summary.push(`${name} ${pct(share)}`);
  }
  split.setAttribute("aria-label", hasComb ? summary.join(", ") : "No comb visible");

  const body = $("resources").tBodies[0];
  body.replaceChildren();
  for (const key of ORDER) {
    const r = c.resources[key];
    const tr = document.createElement("tr");
    const name = document.createElement("td");
    name.append(swatch(result.colours[key]), LABELS[key]);
    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("span");
    fill.style.width = (hasComb ? r.share * 100 : 0) + "%";
    fill.style.background = result.colours[key];
    bar.append(fill);
    name.append(bar);
    const share = document.createElement("td");
    share.textContent = hasComb ? pct(r.share) : "–";
    const cells = document.createElement("td");
    cells.textContent = hasComb ? num(r.cells) : "–";
    tr.append(name, share, cells);
    body.append(tr);
  }
  $("comb-note").textContent = hasComb
    ? `About ${num(c.visible_cells)} cells visible.`
    : "No open comb could be made out in this photo.";

  $("overlay").src = result.overlay;
  $("overlay").hidden = !$("show-comb").checked;
  drawBoxes();
}

function swatch(colour) {
  const s = document.createElement("span");
  s.className = "swatch";
  s.style.background = colour;
  return s;
}

function clearResults() {
  current = null;
  $("boxes").replaceChildren();
  $("overlay").hidden = true;
  $("overlay").removeAttribute("src");
  $("cover-bar").style.width = "0";
}

async function readError(res) {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
  } catch (_) { /* not JSON */ }
  return "The photo could not be analyzed. Try again in a moment.";
}

function markThumb(slug) {
  for (const b of $("thumbs").children) b.setAttribute("aria-pressed", String(b.dataset.slug === slug));
}

async function showSample(sample) {
  const id = ++requestId;
  showError("");
  clearResults();
  markThumb(sample.slug);
  history.replaceState(null, "", "#" + encodeURIComponent(sample.slug));
  $("photo").src = sample.image;
  $("photo").alt = sample.title;
  const credit = $("credit");
  credit.replaceChildren();
  const link = document.createElement("a");
  link.href = sample.source;
  link.textContent = sample.title;
  link.rel = "noopener";
  link.target = "_blank";
  credit.append("Photo: ", link, ` by ${sample.author || "unknown author"}, ${sample.license}, via Wikimedia Commons.`);
  setStatus("Analyzing…");
  try {
    const res = await fetch(`/api/samples/${encodeURIComponent(sample.slug)}/analysis`);
    if (id !== requestId) return;
    if (!res.ok) throw new Error(await readError(res));
    const result = await res.json();
    if (id !== requestId) return;
    render(result);
  } catch (err) {
    if (id === requestId) showError(err.message || "The photo could not be analyzed.");
  } finally {
    if (id === requestId) setStatus("");
  }
}

async function upload(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    showError("That file is not an image. Choose a JPEG or PNG photo.");
    return;
  }
  if (file.size > 15 * 1024 * 1024) {
    showError("That photo is larger than 15 MB. Resize it or export a smaller copy and try again.");
    return;
  }
  const id = ++requestId;
  showError("");
  clearResults();
  markThumb(null);
  history.replaceState(null, "", location.pathname);
  const url = URL.createObjectURL(file);
  $("photo").src = url;
  $("photo").alt = "Your uploaded photo";
  $("credit").textContent = "Your photo is analyzed and then discarded. It is not saved.";
  setStatus("Analyzing your photo. A crowded frame can take up to a minute.");
  try {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch("/api/analyze", { method: "POST", body: form });
    if (id !== requestId) return;
    if (!res.ok) throw new Error(await readError(res));
    const result = await res.json();
    if (id !== requestId) return;
    render(result);
  } catch (err) {
    if (id === requestId) {
      showError(err instanceof TypeError
        ? "Could not reach the server. Check your connection and try again."
        : err.message);
    }
  } finally {
    if (id === requestId) setStatus("");
  }
}

async function init() {
  $("file").addEventListener("change", (e) => { upload(e.target.files[0]); e.target.value = ""; });
  $("show-bees").addEventListener("change", drawBoxes);
  $("show-queen").addEventListener("change", drawBoxes);
  $("show-comb").addEventListener("change", (e) => { $("overlay").hidden = !e.target.checked || !current; });

  const stage = $("stage");
  stage.addEventListener("dragover", (e) => { e.preventDefault(); stage.classList.add("drag"); });
  stage.addEventListener("dragleave", () => stage.classList.remove("drag"));
  stage.addEventListener("drop", (e) => {
    e.preventDefault();
    stage.classList.remove("drag");
    upload(e.dataTransfer.files[0]);
  });

  try {
    const res = await fetch("/api/samples");
    if (!res.ok) throw new Error();
    const samples = await res.json();
    const thumbs = $("thumbs");
    for (const s of samples) {
      const b = document.createElement("button");
      b.type = "button";
      b.dataset.slug = s.slug;
      b.setAttribute("aria-pressed", "false");
      const img = document.createElement("img");
      img.src = s.thumb;
      img.alt = s.title;
      img.loading = "lazy";
      const cap = document.createElement("span");
      cap.textContent = s.title;
      b.append(img, cap);
      b.addEventListener("click", () => showSample(s));
      thumbs.append(b);
    }
    // A link such as /#frame-corps opens that sample directly.
    const wanted = decodeURIComponent(location.hash.slice(1));
    const first = samples.find((s) => s.slug === wanted) || samples[0];
    if (first) showSample(first);
  } catch (_) {
    showError("The sample photos could not be loaded. Reload the page, or upload your own photo.");
  }
}

init();
