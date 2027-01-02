import { names, policies, pct, findCell, review, noteKey } from "./engine.mjs";
const $ = (id) => document.getElementById(id);
const state = {
  dataset: "optdigits",
  seed: 0,
  mode: "heldout",
  rate: 0.2,
  policy: "agreement",
  depth: 5,
};
let data = null,
  timer = null,
  undo = null;
const motion = matchMedia("(prefers-reduced-motion: reduce)");
const f = (v) => (v === null ? "—" : Number(v).toFixed(3));
function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = motion.matches ? "Use Next layer" : "Play layers";
  $("play").disabled = motion.matches;
}
function safeNote() {
  try {
    return localStorage.getItem(noteKey(state)) || "";
  } catch {
    $("note-status").textContent =
      "Storage is unavailable. Export your review to keep it.";
    return "";
  }
}
function loadNote() {
  $("note-status").textContent = "";
  $("note").value = safeNote();
  undo = null;
  $("undo").disabled = true;
}
function buttons(group, key, value) {
  for (const b of $(group).querySelectorAll("button"))
    b.setAttribute("aria-pressed", String(b.dataset[key] === String(value)));
}
function line(points, color, dash = "") {
  return `<polyline points="${points.map(([x, y]) => `${x},${y}`).join(" ")}" fill="none" stroke="${color}" stroke-width="2.5" ${dash ? `stroke-dasharray="${dash}"` : ""} stroke-linejoin="round"/>`;
}
function chart(
  series,
  {
    width = 600,
    height = 250,
    depth = state.depth,
    thresholds = [],
    title = "Layer trace",
    maxDepth = 10,
  } = {},
) {
  const W = width,
    H = height,
    L = 42,
    R = 18,
    T = 18,
    B = 32,
    w = W - L - R,
    h = H - T - B;
  const x = (i) => L + (i * w) / (maxDepth - 1),
    y = (v) => T + (1 - v) * h;
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}"><rect width="${W}" height="${H}" fill="#f0f3e8"/>`;
  for (const v of [0, 0.25, 0.5, 0.75, 1])
    s += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="#c4d0c9"/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end" fill="#4d666c">${v.toFixed(2)}</text>`;
  for (let i = 0; i < maxDepth; i++)
    s += `<text x="${x(i)}" y="${H - 10}" text-anchor="middle" fill="#4d666c">${i + 1}</text>`;
  for (const t of thresholds)
    s += `<line x1="${L}" x2="${W - R}" y1="${y(t.v)}" y2="${y(t.v)}" stroke="${t.color}" stroke-dasharray="5 4"/>`;
  s += `<line x1="${x(4)}" x2="${x(4)}" y1="${T}" y2="${H - B}" stroke="#637e39" stroke-dasharray="3 4"/><line x1="${x(Math.min(depth, maxDepth) - 1)}" x2="${x(Math.min(depth, maxDepth) - 1)}" y1="${T}" y2="${H - B}" stroke="#18343c"/>`;
  for (const seriesItem of series) {
    const pts = seriesItem.values
      .map((v, i) => (v === null ? null : [x(i), y(v)]))
      .filter(Boolean);
    s += line(pts, seriesItem.color, seriesItem.dash);
    const v = seriesItem.values[Math.min(depth, maxDepth) - 1];
    if (v !== null)
      s += `<circle cx="${x(Math.min(depth, maxDepth) - 1)}" cy="${y(v)}" r="4" fill="${seriesItem.color}" stroke="#f0f3e8" stroke-width="1.5"/>`;
  }
  return s + "</svg>";
}
function plotWidth(id) {
  return Math.max(190, Math.min(600, Math.floor($(id).getBoundingClientRect().width)));
}
function drawPlots(c) {
  $("quality").innerHTML = chart(
    [
      { color: "#235e80", values: c.layers.map((v) => v.single_a.auroc) },
      {
        color: "#995b20",
        dash: "6 3",
        values: c.layers.map((v) => v.single_b.auroc),
      },
      { color: "#526823", values: c.layers.map((v) => v.paired.auroc) },
    ],
    {
      width: plotWidth("quality"),
      title: `${names[c.dataset]}, seed ${c.seed}: AUROC across ten depths; numeric alternative below`,
    },
  );
  $("stability").innerHTML = chart(
    [
      {
        color: "#235e80",
        values: c.route.trace.map((v) => v.cross_context_jaccard),
      },
      {
        color: "#995b20",
        dash: "6 3",
        values: c.route.trace.map((v) => v.previous_layer_jaccard),
      },
    ],
    {
      width: plotWidth("stability"),
      height: 240,
      maxDepth: 5,
      thresholds: [
        { v: 0.8, color: "#235e80" },
        { v: 0.9, color: "#995b20" },
      ],
      title:
        "Cross-context and consecutive-layer alert-set Jaccard through the depth-five cap",
    },
  );
}
let renderedPlotWidths = [];
const plotSizeObserver = new ResizeObserver(() => {
  const nextWidths = [plotWidth("quality"), plotWidth("stability")];
  if (nextWidths.every((width, index) => width === renderedPlotWidths[index])) return;
  renderedPlotWidths = nextWidths;
  if (data) drawPlots(findCell(data, state));
});
plotSizeObserver.observe($("quality"));
plotSizeObserver.observe($("stability"));

function draw() {
  const c = findCell(data, state),
    m = c.methods[state.policy];
  $("condition").textContent =
    `${names[c.dataset]} · seed ${c.seed} · ${c.mode === "heldout" ? "held-out anomalies" : "query siblings"} · ${Math.floor(c.nominal_rate * 512)}/512 polluted context rows (${pct(c.actual_context_pollution)}) · 512 queries`;
  buttons("datasets", "dataset", state.dataset);
  buttons("modes", "mode", state.mode);
  buttons("policies", "policy", state.policy);
  drawPlots(c);
  $("decision").textContent =
    `Depth ${c.route.depth} · ${c.route.reason === "agreement" ? "agreement exit" : "forced cap"}`;
  $("route-text").textContent =
    c.route.reason === "agreement"
      ? "The fixed stability test was met twice consecutively."
      : "The rule never met both stability tests twice in a row. It stopped because its budget ended.";
  const t = c.route.trace[Math.min(state.depth, c.route.depth) - 1];
  $("step-status").textContent =
    state.depth > c.route.depth
      ? `Inspecting layer ${state.depth} retrospectively. The policy already stopped at ${c.route.depth}.`
      : `At layer ${state.depth}: cross-context ${f(t.cross_context_jaccard)}; consecutive-layer ${f(t.previous_layer_jaccard)}; stability streak ${t.streak}/2.`;
  $("depth").value = state.depth;
  $("depth-value").textContent = state.depth;
  $("prev").disabled = state.depth === 1;
  $("next").disabled = state.depth === 10;
  $("metrics").innerHTML =
    `<div><dt>${policies[state.policy]} · AUROC</dt><dd>${f(m.metrics.auroc)}</dd></div><div><dt>Average precision</dt><dd>${f(m.metrics.average_precision)}</dd></div><div><dt>Precision at 102 alerts</dt><dd>${pct(m.metrics.precision_at_102)}</dd></div><div><dt>Logical layer-equivalents</dt><dd>${m.layer_equivalents}<small> / max 10</small></dd></div>`;
}
function table(headers, rows, caption) {
  return `<div class="table-wrap" tabindex="0" role="region" aria-label="${caption}"><table><caption>${caption}</caption><thead><tr>${headers.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr>${row.map((v, i) => (i === 0 ? `<th scope="row">${v}</th>` : `<td>${v}</td>`)).join("")}</tr>`).join("")}</tbody></table></div>`;
}
function numeric() {
  const c = findCell(data, state);
  $("numeric-condition").textContent = $("condition").textContent;
  $("numeric-body").innerHTML =
    "<h3>All registered controls</h3>" +
    table(
      [
        "Policy",
        "AUROC",
        "AP",
        "Precision / 102",
        "Recall / 102",
        "Logical cost",
      ],
      Object.entries(c.methods).map(([k, v]) => [
        policies[k],
        f(v.metrics.auroc),
        f(v.metrics.average_precision),
        pct(v.metrics.precision_at_102),
        pct(v.metrics.recall_at_102),
        v.layer_equivalents,
      ]),
      "Saved policy metrics; logical cost is not measured speed",
    ) +
    "<h3>Ten-depth ranking trace</h3>" +
    table(
      [
        "Layer",
        "A AUROC",
        "B AUROC",
        "Paired AUROC",
        "Cross-context Jaccard",
        "Prior-layer Jaccard",
        "Streak",
      ],
      c.layers.map((v, i) => [
        v.depth,
        f(v.single_a.auroc),
        f(v.single_b.auroc),
        f(v.paired.auroc),
        i < 5 ? f(c.route.trace[i].cross_context_jaccard) : "Not used",
        i < 5 ? f(c.route.trace[i].previous_layer_jaccard) : "Not used",
        i < 5 ? c.route.trace[i].streak : "Not used",
      ]),
      "Ranking trace and frozen stopping tests",
    ) +
    "<h3>Twelve illustrative queries</h3><p>Lowest row hashes, not selected for an interesting result. Labels are evaluation annotations; these are 12 of 512 queries.</p>" +
    table(
      [
        "Original row ID",
        "Anomaly label",
        `A score at layer ${state.depth}`,
        `B score at layer ${state.depth}`,
      ],
      c.queries.map((q) => [
        q.row_id,
        q.label,
        f(q.a[state.depth - 1]),
        f(q.b[state.depth - 1]),
      ]),
      "Hash-selected query scores at the inspected layer",
    );
  $("numeric").showModal();
  $("close").focus();
}
function secondary() {
  $("secondary").innerHTML = table(
    [
      "Mode",
      "Nominal pollution",
      "Policy",
      "Mean AUROC",
      "Mean AP",
      "Logical cost",
    ],
    data.summary.secondary.map((s) => [
      s.mode,
      pct(s.nominal_rate),
      policies[s.method],
      f(s.mean_auroc),
      f(s.mean_average_precision),
      f(s.mean_layer_equivalents),
    ]),
    "All 56 registered secondary summaries; 32 conditions per row",
  );
}
async function load() {
  $("error").hidden = true;
  $("loading").hidden = false;
  $("workspace").hidden = true;
  try {
    let response = await fetch("evidence.json.gz", { cache: "no-cache" });
    if (!response.ok) throw Error(`Evidence HTTP ${response.status}`);
    if (typeof DecompressionStream === "undefined") {
      response = await fetch("evidence.json", { cache: "no-cache" });
      if (!response.ok) throw Error(`Evidence HTTP ${response.status}`);
      data = await response.json();
    } else {
      data = await new Response(
        response.body.pipeThrough(new DecompressionStream("gzip")),
      ).json();
    }
    if (data.schema !== 1 || data.cells.length !== 256)
      throw Error("Evidence schema or condition count differs");
    draw();
    secondary();
    loadNote();
    $("workspace").hidden = false;
  } catch (error) {
    data = null;
    $("error").hidden = false;
    console.error(error);
  } finally {
    $("loading").hidden = true;
  }
}
$("retry").addEventListener("click", load);
for (const b of $("datasets").querySelectorAll("button"))
  b.addEventListener("click", () => {
    stop();
    state.dataset = b.dataset.dataset;
    loadNote();
    draw();
  });
for (const b of $("modes").querySelectorAll("button"))
  b.addEventListener("click", () => {
    stop();
    state.mode = b.dataset.mode;
    loadNote();
    draw();
  });
for (const id of ["seed", "rate"])
  $(id).addEventListener("change", () => {
    stop();
    state[id] = +$(id).value;
    loadNote();
    draw();
  });
for (const b of $("policies").querySelectorAll("button"))
  b.addEventListener("click", () => {
    state.policy = b.dataset.policy;
    $("control").value = "";
    draw();
  });
$("control").addEventListener("change", () => {
  if ($("control").value) {
    state.policy = $("control").value;
    draw();
  }
});
function step(d) {
  stop();
  state.depth = Math.max(1, Math.min(10, state.depth + d));
  draw();
}
$("prev").addEventListener("click", () => step(-1));
$("next").addEventListener("click", () => step(1));
$("depth").addEventListener("input", () => {
  stop();
  state.depth = +$("depth").value;
  draw();
});
$("play").addEventListener("click", () => {
  if (timer) {
    stop();
    return;
  }
  if (motion.matches) return;
  if (state.depth === 10) state.depth = 1;
  $("play").textContent = "Pause layers";
  draw();
  timer = setInterval(() => {
    state.depth++;
    draw();
    if (state.depth === 10) stop();
  }, 750);
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
new IntersectionObserver((entries) => {
  if (!entries[0].isIntersecting) stop();
}).observe($("quality"));
motion.addEventListener("change", stop);
$("save").addEventListener("click", () => {
  try {
    localStorage.setItem(noteKey(state), $("note").value);
    $("note-status").textContent =
      "Note saved in this browser for this condition.";
  } catch {
    $("note-status").textContent =
      "Storage failed. Export the review to keep your note.";
  }
});
$("clear").addEventListener("click", () => {
  undo = { text: $("note").value, saved: safeNote() };
  $("note").value = "";
  $("undo").disabled = false;
  try {
    localStorage.removeItem(noteKey(state));
    $("note-status").textContent =
      "Note cleared. Undo is available until you change conditions.";
  } catch {
    $("note-status").textContent =
      "Text cleared; stored note could not be removed.";
  }
});
$("undo").addEventListener("click", () => {
  if (!undo) return;
  $("note").value = undo.text;
  try {
    if (undo.saved) localStorage.setItem(noteKey(state), undo.saved);
    else localStorage.removeItem(noteKey(state));
    $("note-status").textContent = "Previous note restored.";
  } catch {
    $("note-status").textContent =
      "Text restored; browser storage could not be restored.";
  }
  undo = null;
  $("undo").disabled = true;
});
$("export").addEventListener("click", () => {
  const payload = review(data, state, $("note").value),
    url = URL.createObjectURL(
      new Blob([JSON.stringify(payload, null, 2) + "\n"], {
        type: "application/json",
      }),
    ),
    a = document.createElement("a");
  a.href = url;
  a.download = `context-echo-${state.dataset}-${state.seed}-${state.mode}-${Math.round(state.rate * 100)}-${state.policy}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
  $("note-status").textContent =
    "Review prepared for download, including your current note.";
});
$("numbers").addEventListener("click", () => {
  stop();
  numeric();
});
$("close").addEventListener("click", () => $("numeric").close());
$("theme").addEventListener("click", () => {
  const light = document.body.classList.toggle("light");
  $("theme").textContent = light ? "Dark" : "Light";
  $("theme").setAttribute(
    "aria-label",
    light ? "Use dark theme" : "Use light theme",
  );
});
stop();
load();
