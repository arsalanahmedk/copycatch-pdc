"use strict";

const state = {
  documents: [],
  jobId: null,
  result: null,
  pollTimer: null,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function showToast(message, isError = false) {
  const toast = $("toast");
  toast.textContent = message;
  toast.className = isError ? "toast error" : "toast";
  toast.hidden = false;
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => { toast.hidden = true; }, 4500);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  let data = {};
  try { data = await response.json(); } catch { /* keep empty */ }
  if (!response.ok) {
    throw new Error(data.error || `Request failed (${response.status})`);
  }
  return data;
}

function wordCount(text) {
  return text.trim() ? text.trim().split(/\s+/).length : 0;
}

function initials(name) {
  return name.split(/\s+/).slice(0, 2).map((part) => part[0] || "").join("").toUpperCase() || "?";
}

/* ---------------- Documents ---------------- */
function renderDocuments() {
  const list = $("docList");
  const count = state.documents.length;
  $("docCountBadge").textContent = `${count} added`;
  $("kpiDocs").textContent = count;
  $("kpiPairs").textContent = Math.max(0, count * (count - 1) / 2).toLocaleString();
  $("runBtn").disabled = count < 2;

  if (!count) {
    list.innerHTML = '<div class="empty">No assignments yet. Load the sample class to see CopyCatch work.</div>';
    return;
  }
  list.innerHTML = state.documents.map((doc, index) => `
    <div class="doc-item">
      <div class="doc-avatar">${escapeHtml(initials(doc.name))}</div>
      <div class="doc-meta">
        <div class="doc-name">${escapeHtml(doc.name)}</div>
        <div class="doc-sub">${wordCount(doc.text)} words</div>
      </div>
      <button class="doc-remove" data-remove="${index}" title="Remove" aria-label="Remove ${escapeHtml(doc.name)}">×</button>
    </div>`).join("");

  list.querySelectorAll("[data-remove]").forEach((button) => {
    button.addEventListener("click", () => {
      state.documents.splice(Number(button.dataset.remove), 1);
      renderDocuments();
    });
  });
}

function addDocuments(documents, replace = false) {
  const valid = documents.filter((doc) => doc.text && doc.text.trim().length >= 20);
  if (!valid.length) {
    showToast("No readable assignment text was found.", true);
    return;
  }
  state.documents = replace ? valid : state.documents.concat(valid);
  if (state.documents.length > 300) {
    state.documents = state.documents.slice(0, 300);
    showToast("Only the first 300 assignments were kept.", true);
  }
  renderDocuments();
  showToast(`${valid.length} assignment(s) added. ${state.documents.length} ready.`);
}

async function readFiles(files) {
  const documents = [];
  for (const file of files) {
    if (!file.name.toLowerCase().endsWith(".txt")) {
      showToast(`Skipped ${file.name}: only .txt files are supported.`, true);
      continue;
    }
    const text = await file.text();
    documents.push({
      name: file.name.replace(/\.txt$/i, "").replaceAll("_", " "),
      text,
    });
  }
  addDocuments(documents);
}

/* ---------------- Status / history ---------------- */
async function loadStatus() {
  try {
    const status = await api("/api/status");
    const pill = $("statusPill");
    if (status.mode === "MPI") {
      pill.className = "status-pill ok";
      $("statusText").textContent =
        `MPI mode · ${status.worker_processes} workers ready`;
    } else {
      pill.className = "status-pill warn";
      $("statusText").textContent = "Single-process demo mode";
    }
  } catch {
    $("statusPill").className = "status-pill warn";
    $("statusText").textContent = "Server not reachable";
  }
}

async function loadHistory() {
  try {
    const { history } = await api("/api/history");
    const body = $("historyBody");
    if (!history.length) return;
    body.innerHTML = history.map((item) => `
      <tr>
        <td>${escapeHtml(item.time)}</td>
        <td>${item.documents}</td>
        <td>${item.comparisons == null ? "—" : item.comparisons.toLocaleString()}</td>
        <td>${item.flagged_count == null ? "—" : item.flagged_count}</td>
        <td>${item.parallel_seconds == null ? "—" : item.parallel_seconds + " sec"}</td>
        <td>${item.speedup == null || item.speedup < 1 ? "—" : item.speedup + "×"}</td>
        <td>${escapeHtml(item.status)}</td>
      </tr>`).join("");
  } catch { /* history is optional */ }
}

/* ---------------- Analysis ---------------- */
function setProgress(stage, percent, note = "") {
  $("progressWrap").hidden = false;
  $("progressStage").textContent = stage;
  $("progressPercent").textContent = `${percent}%`;
  $("progressFill").style.width = `${percent}%`;
  $("progressNote").textContent = note;
}

async function runAnalysis() {
  if (state.documents.length < 2) {
    showToast("Add at least 2 assignments first.", true);
    return;
  }
  $("runBtn").disabled = true;
  $("runBtn").textContent = "Analysing…";
  setProgress("Sending assignments to the server", 2);
  try {
    const { job_id } = await api("/api/analyze", {
      method: "POST",
      body: JSON.stringify({
        documents: state.documents,
        threshold: Number($("threshold").value),
        compare_sequential: $("compareSeq").checked,
      }),
    });
    state.jobId = job_id;
    pollJob();
  } catch (error) {
    showToast(error.message, true);
    resetRunButton();
  }
}

function resetRunButton() {
  $("runBtn").disabled = state.documents.length < 2;
  $("runBtn").textContent = "Run Analysis";
}

async function pollJob() {
  clearTimeout(state.pollTimer);
  try {
    const job = await api(`/api/jobs/${state.jobId}`);
    setProgress(job.stage, job.progress_percent,
      job.status === "running" ? "MPI workers are comparing pairs in parallel." : "");
    if (job.status === "running") {
      state.pollTimer = setTimeout(pollJob, 400);
      return;
    }
    resetRunButton();
    if (job.status === "error") {
      showToast(job.error || "Analysis failed.", true);
      return;
    }
    state.result = job.result;
    renderResults(job.result);
    loadHistory();
    document.getElementById("results").scrollIntoView({ behavior: "smooth" });
    showToast(`Analysis finished: ${job.result.flagged_count} flagged pair(s) found.`);
  } catch (error) {
    showToast(error.message, true);
    resetRunButton();
  }
}

/* ---------------- Results ---------------- */
function riskClass(risk) {
  return `risk risk-${risk.toLowerCase()}`;
}

function similarityColor(score) {
  if (score >= 60) return "#dc2626";
  if (score >= 40) return "#ea580c";
  if (score >= 25) return "#eab308";
  return "#22c55e";
}

function renderResults(result) {
  $("resultsEmpty").hidden = true;
  $("resultsBody").hidden = false;
  $("csvBtn").disabled = false;
  $("jsonBtn").disabled = false;
  $("kpiFlagged").textContent = result.flagged_count;
  $("kpiTime").textContent = `${result.parallel_seconds} sec`;
  $("kpiSpeedup").textContent = result.speedup && result.speedup >= 1
    ? `${result.speedup}× faster than sequential (${result.sequential_seconds} sec)`
    : result.speedup
      ? `small class: MPI overhead dominates (sequential ${result.sequential_seconds} sec)`
    : (result.sequential_seconds
        ? `sequential took ${result.sequential_seconds} sec`
        : "speedup not measured");

  const highest = result.top_pairs[0];
  $("resultSummary").innerHTML =
    `Checked <strong>${result.comparisons.toLocaleString()} pairs</strong> from ` +
    `<strong>${result.documents} assignments</strong> in ` +
    `<strong>${result.parallel_seconds} seconds</strong> using ` +
    `<strong>${result.workers_used} ${result.execution_mode === "MPI" ? "MPI worker(s)" : "process (demo mode)"}</strong>. ` +
    `<strong>${result.flagged_count} pair(s)</strong> reached the ${result.threshold}% threshold.` +
    (highest
      ? ` Highest similarity: <strong>${escapeHtml(highest.name_a)} ↔ ${escapeHtml(highest.name_b)} (${highest.similarity}%)</strong>.`
      : "");

  $("workerList").innerHTML = result.worker_stats.map((worker) => `
    <div class="worker-item">
      <strong>${result.execution_mode === "MPI" ? `Worker rank ${worker.worker_rank}` : "Single process"}</strong>
      <span>${worker.pairs.toLocaleString()} pairs · ${worker.chunks} chunk(s) · ${worker.seconds} sec</span>
    </div>`).join("");

  const flaggedBody = $("flaggedBody");
  $("noFlagged").hidden = result.flagged.length > 0;
  flaggedBody.innerHTML = result.flagged.map((pair) => `
    <tr>
      <td><strong>${escapeHtml(pair.name_a)}</strong></td>
      <td><strong>${escapeHtml(pair.name_b)}</strong></td>
      <td class="sim-cell"><strong>${pair.similarity}%</strong>
        <div class="sim-bar"><div class="sim-fill" style="width:${pair.similarity}%;background:${similarityColor(pair.similarity)}"></div></div></td>
      <td>${pair.word_overlap_percent}%</td>
      <td>${pair.phrase_overlap_percent}%</td>
      <td><strong>${pair.judge_percent ?? "—"}%</strong></td>
      <td><span class="${riskClass(pair.risk)}">${escapeHtml(pair.risk)}</span></td>
      <td><button class="btn btn-secondary" data-pair="${pair.i},${pair.j}">Evidence</button></td>
    </tr>`).join("");
  flaggedBody.querySelectorAll("[data-pair]").forEach((button) => {
    button.addEventListener("click", () => {
      const [i, j] = button.dataset.pair.split(",").map(Number);
      openEvidence(i, j);
    });
  });

  const labels = ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"];
  const maxBucket = Math.max(...result.distribution, 1);
  $("distribution").innerHTML = result.distribution.map((count, index) => `
    <div class="dist-row">
      <span>${labels[index]}</span>
      <div class="dist-bar"><div class="dist-fill" style="width:${count / maxBucket * 100}%"></div></div>
      <strong>${count}</strong>
    </div>`).join("");

  $("studentBody").innerHTML = result.students.slice(0, 12).map((student) => `
    <tr>
      <td><strong>${escapeHtml(student.name)}</strong></td>
      <td>${student.words}</td>
      <td><strong style="color:${similarityColor(student.highest_similarity)}">${student.highest_similarity}%</strong></td>
      <td>${student.flagged_pairs}</td>
    </tr>`).join("");

  renderHeatmap(result);
}

function heatColor(score) {
  if (score >= 80) return ["#991b1b", "#ffffff"];
  if (score >= 60) return ["#dc2626", "#ffffff"];
  if (score >= 40) return ["#fdba74", "#7c2d12"];
  if (score >= 25) return ["#fde68a", "#713f12"];
  if (score >= 10) return ["#dbeafe", "#1e3a5f"];
  return ["#f1f5f9", "#64748b"];
}

function renderHeatmap(result) {
  const wrap = $("heatmapWrap");
  if (!result.matrix) {
    wrap.innerHTML = '<div class="empty">Heatmap is shown for up to 30 assignments. For a large class, use the flagged-pairs table above.</div>';
    return;
  }
  const short = (name) => name.split(/\s+/)[0];
  let html = '<table class="heatmap"><tr><th></th>' +
    result.names.map((name) => `<th title="${escapeHtml(name)}">${escapeHtml(short(name))}</th>`).join("") +
    "</tr>";
  result.matrix.forEach((row, i) => {
    html += `<tr><th title="${escapeHtml(result.names[i])}">${escapeHtml(short(result.names[i]))}</th>`;
    row.forEach((score, j) => {
      const [bg, fg] = i === j ? ["#12263f", "#ffffff"] : heatColor(score);
      html += `<td style="background:${bg};color:${fg}" title="${escapeHtml(result.names[i])} ↔ ${escapeHtml(result.names[j])}: ${score}%">${i === j ? "—" : Math.round(score)}</td>`;
    });
    html += "</tr>";
  });
  wrap.innerHTML = html + "</table>";
}

/* ---------------- Evidence modal ---------------- */
function highlightSentences(text, sentences) {
  let html = escapeHtml(text);
  for (const sentence of sentences) {
    const escaped = escapeHtml(sentence);
    if (escaped && html.includes(escaped)) {
      html = html.replace(escaped, `<mark>${escaped}</mark>`);
    }
  }
  return html;
}

async function openEvidence(i, j) {
  try {
    const detail = await api(`/api/jobs/${state.jobId}/pair?i=${i}&j=${j}`);
    $("modalTitle").textContent = `${detail.name_a} ↔ ${detail.name_b}`;
    $("modalSub").textContent =
      "Similarity is evidence for teacher review, not automatic proof of cheating.";
    $("modalScores").innerHTML = `
      <span class="score-chip">AI Judge ${detail.judge_percent ?? "—"}% copied/paraphrased</span>
      <span class="score-chip">Overall ${detail.similarity}%</span>
      <span class="score-chip">TF-IDF cosine ${detail.cosine_percent}%</span>
      <span class="score-chip">Word overlap ${detail.word_overlap_percent}%</span>
      <span class="score-chip">Phrase overlap ${detail.phrase_overlap_percent}%</span>
      <span class="${riskClass(detail.risk)}">${escapeHtml(detail.risk)} risk</span>`;
    $("modalSentences").innerHTML = detail.common_sentences.length
      ? detail.common_sentences.map((item) => `
          <div class="sentence-pair">
            <div class="match">${item.match_percent}% sentence match</div>
            <div><strong>${escapeHtml(detail.name_a)}:</strong> ${escapeHtml(item.sentence_a)}</div>
            <div><strong>${escapeHtml(detail.name_b)}:</strong> ${escapeHtml(item.sentence_b)}</div>
          </div>`).join("")
      : '<div class="empty">No near-identical sentences. The similarity comes from shared vocabulary and phrasing, which can also happen in honest answers on the same topic.</div>';
    $("modalTerms").innerHTML = detail.common_terms.length
      ? detail.common_terms.map((term) => `<span class="chip">${escapeHtml(term)}</span>`).join("")
      : '<span class="empty">No shared terms.</span>';
    $("modalNameA").textContent = detail.name_a;
    $("modalNameB").textContent = detail.name_b;
    $("modalTextA").innerHTML = highlightSentences(
      detail.text_a, detail.common_sentences.map((item) => item.sentence_a));
    $("modalTextB").innerHTML = highlightSentences(
      detail.text_b, detail.common_sentences.map((item) => item.sentence_b));
    $("modalBackdrop").hidden = false;
  } catch (error) {
    showToast(error.message, true);
  }
}

function closeModal() {
  $("modalBackdrop").hidden = true;
}

/* ---------------- Downloads ---------------- */
function download(filename, content, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

function downloadCsv() {
  if (!state.result) return;
  const rows = [[
    "Student A", "Student B", "Similarity %", "TF-IDF cosine %",
    "Word overlap %", "Phrase overlap %", "Risk",
  ]];
  for (const pair of state.result.top_pairs) {
    rows.push([
      pair.name_a, pair.name_b, pair.similarity, pair.cosine_percent,
      pair.word_overlap_percent, pair.phrase_overlap_percent, pair.risk,
    ]);
  }
  const csv = rows
    .map((row) => row.map((cell) => `"${String(cell).replaceAll('"', '""')}"`).join(","))
    .join("\n");
  download("copycatch-results.csv", csv, "text/csv");
}

function downloadJson() {
  if (!state.result) return;
  download("copycatch-results.json",
    JSON.stringify(state.result, null, 2), "application/json");
}

/* ---------------- Events ---------------- */
function init() {
  renderDocuments();
  loadStatus();
  loadHistory();

  $("threshold").addEventListener("input", (event) => {
    $("thresholdValue").textContent = `${event.target.value}%`;
  });

  $("fileInput").addEventListener("change", (event) => {
    readFiles([...event.target.files]);
    event.target.value = "";
  });

  const dropzone = $("dropzone");
  ["dragenter", "dragover"].forEach((name) =>
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.add("drag");
    }));
  ["dragleave", "drop"].forEach((name) =>
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.remove("drag");
    }));
  dropzone.addEventListener("drop", (event) => {
    readFiles([...event.dataTransfer.files]);
  });

  $("sampleBtn").addEventListener("click", async () => {
    try {
      const { documents } = await api("/api/sample");
      addDocuments(documents, true);
    } catch (error) { showToast(error.message, true); }
  });

  $("largeBtn").addEventListener("click", async () => {
    try {
      showToast("Generating a large class of 200 assignments…");
      const { documents } = await api("/api/large-sample?count=200");
      addDocuments(documents, true);
    } catch (error) { showToast(error.message, true); }
  });

  $("pasteBtn").addEventListener("click", () => {
    const name = $("pasteName").value.trim();
    const text = $("pasteText").value.trim();
    if (!name || text.length < 20) {
      showToast("Enter a student name and at least 20 characters of text.", true);
      return;
    }
    addDocuments([{ name, text }]);
    $("pasteName").value = "";
    $("pasteText").value = "";
  });

  $("clearBtn").addEventListener("click", () => {
    state.documents = [];
    renderDocuments();
  });

  $("runBtn").addEventListener("click", runAnalysis);
  $("csvBtn").addEventListener("click", downloadCsv);
  $("jsonBtn").addEventListener("click", downloadJson);
  $("modalClose").addEventListener("click", closeModal);
  $("modalBackdrop").addEventListener("click", (event) => {
    if (event.target === $("modalBackdrop")) closeModal();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeModal();
  });

  document.querySelectorAll(".nav-item").forEach((item) => {
    item.addEventListener("click", () => {
      document.querySelectorAll(".nav-item")
        .forEach((nav) => nav.classList.remove("active"));
      item.classList.add("active");
    });
  });
}

document.addEventListener("DOMContentLoaded", init);
