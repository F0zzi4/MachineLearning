const EXAMPLES = {
  world: {
    title: "UN Security Council meets to discuss Middle East ceasefire",
    description: "Diplomats from several nations gathered in New York to negotiate a temporary truce and humanitarian aid corridors following days of tensions."
  },
  sports: {
    title: "Juventus wins dramatic Serie A derby with late header",
    description: "A stoppage-time goal secured all three points in front of a packed stadium, moving the club to the top of the league standings."
  },
  business: {
    title: "Central bank signals slower rate cuts amid inflation worries",
    description: "Investors reacted cautiously as bond yields climbed and quarterly earnings forecasts reflected tighter corporate borrowing conditions."
  },
  scitech: {
    title: "NASA telescope captures high-resolution image of distant exoplanet",
    description: "Astronomers analyzed infrared spectroscopy data revealing atmospheric water vapor and carbon dioxide on a planet orbiting a red dwarf star."
  },
  ambiguous: {
    title: "Major acquisition reshapes global market leadership",
    description: "The semiconductor chipmaker will integrate cloud AI processors and server software into its enterprise data center division after the $12 billion merger."
  }
};

const FIGURE_LABELS = {
  "metrics_comparison.png": "Confronto metriche",
  "delta_f1_title_to_full.png": "Guadagno Δ F1",
  "per_class_f1_comparison.png": "F1 per classe",
  "confusion_matrices_full_text.png": "Confusion matrix (Testo completo)",
  "confusion_matrices_title.png": "Confusion matrix (Solo titolo)",
  "class_distribution.png": "Distribuzione classi",
  "text_length_distribution.png": "Lunghezza testi"
};

let pollTimer = null;
let autoDownloadTried = false;
let activeFigure = null;
let modelsReady = false;

const $ = (id) => document.getElementById(id);

function setPill(el, text, cls) {
  el.textContent = text;
  el.className = `pill ${cls}`;
}

function renderJob(job) {
  const banner = $("jobBanner");
  const spinner = $("jobSpinner");
  const icon = $("jobIcon");
  const pct = $("jobPct");
  const fill = $("progressFill");
  const bar = $("progressBar");

  if (!job || job.status === "idle") {
    banner.classList.add("hidden");
    return;
  }

  banner.classList.remove("hidden", "done", "error");
  const p = Math.max(0, Math.min(100, Number(job.progress || 0)));
  pct.textContent = `${p}%`;
  fill.style.width = `${p}%`;
  bar.setAttribute("aria-valuenow", String(p));
  $("jobStep").textContent = job.step || "";
  $("jobLogs").textContent = (job.logs || []).join("\n");

  const taskLabels = {
    download: "Download dataset AG News",
    train_fast: "Allenamento veloce (Demo)",
    train_full: "Allenamento completo (GridSearchCV 5-fold)"
  };
  const label = taskLabels[job.task] || "Operazione";

  if (job.status === "running") {
    $("jobTitle").textContent = `${label} in corso...`;
    spinner.classList.remove("hidden");
    icon.classList.add("hidden");
  } else if (job.status === "done") {
    banner.classList.add("done");
    $("jobTitle").textContent = `${label} completato`;
    spinner.classList.add("hidden");
    icon.textContent = "✓";
    icon.classList.remove("hidden");
  } else if (job.status === "error") {
    banner.classList.add("error");
    $("jobTitle").textContent = `${label} fallito`;
    spinner.classList.add("hidden");
    icon.textContent = "!";
    icon.classList.remove("hidden");
  }
}

function setControlsBusy(busy) {
  $("btnDownload").disabled = busy;
  $("btnTrain").disabled = busy;
  $("btnPredict").disabled = busy || !modelsReady;
}

async function fetchStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();

  const missingDeps = data.packages.filter((p) => !p.installed);
  if (missingDeps.length === 0) {
    setPill($("pillDeps"), `Dipendenze: OK (${data.packages.length})`, "ok");
  } else {
    setPill($("pillDeps"), `Dipendenze mancanti: ${missingDeps.length}`, "err");
  }

  $("packagesBar").innerHTML = data.packages
    .map((p) => `<span class="pkg-tag">${p.name}: ${p.installed ? p.version : "mancante"}</span>`)
    .join("");

  if (data.dataset.ready) {
    setPill($("pillData"), "Dataset: AG News pronto", "ok");
  } else {
    setPill($("pillData"), "Dataset: da scaricare", "warn");
  }

  modelsReady = Boolean(data.models_all_ready);
  if (modelsReady) {
    setPill($("pillModels"), "Modelli: allenati (6/6)", "ok");
    $("predictHint").textContent = "Modelli pronti: puoi classificare qualsiasi testo.";
  } else {
    const count = Object.values(data.models || {}).filter(Boolean).length;
    setPill($("pillModels"), `Modelli: ${count}/6`, "warn");
    $("predictHint").textContent = "Allena prima i modelli (punto 1) per abilitare la classificazione.";
  }

  renderJob(data.job);
  const running = data.job && data.job.status === "running";
  setControlsBusy(running);

  // Auto-download dataset on first open if missing
  if (!data.dataset.ready && !running && !autoDownloadTried) {
    autoDownloadTried = true;
    startDownload();
    return;
  }

  if (running) {
    schedulePoll();
  } else if (pollTimer) {
    clearTimeout(pollTimer);
    pollTimer = null;
    loadResults();
  }
}

function schedulePoll() {
  if (pollTimer) clearTimeout(pollTimer);
  pollTimer = setTimeout(fetchStatus, 700);
}

async function startDownload() {
  setControlsBusy(true);
  const res = await fetch("/api/download", { method: "POST" });
  const data = await res.json();
  renderJob(data.job);
  schedulePoll();
}

async function startTraining() {
  const mode = document.querySelector('input[name="trainMode"]:checked').value;
  setControlsBusy(true);
  const res = await fetch("/api/train", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode })
  });
  const data = await res.json();
  if (!res.ok) {
    setControlsBusy(false);
    alert(data.message || "Impossibile avviare l'allenamento.");
    return;
  }
  renderJob(data.job);
  schedulePoll();
}

function renderScoreBars(scores) {
  return scores
    .map((item, idx) => {
      const pct = (item.score * 100).toFixed(1);
      return `
        <div class="score-row ${idx === 0 ? "top" : ""}">
          <span class="score-label">${item.label}</span>
          <div class="score-bar-track">
            <div class="score-bar-fill" style="width:${pct}%"></div>
          </div>
          <span class="score-val">${pct}%</span>
        </div>`;
    })
    .join("");
}

function renderPredictionCard(heading, pred) {
  const note =
    pred.score_type === "probability"
      ? "Probabilità stimate dal modello"
      : "Score softmax sui margini LinearSVC (indicativo, non calibrato)";
  return `
    <div class="pred-card">
      <h3>${heading}</h3>
      <div class="pred-badge">${pred.predicted_class}</div>
      ${renderScoreBars(pred.scores)}
      <p class="muted" style="font-size:0.76rem; margin-top:8px;">${note}</p>
    </div>`;
}

async function handlePredict(e) {
  e.preventDefault();
  const title = $("inputTitle").value.trim();
  const description = $("inputDesc").value.trim();
  const model = $("predictModel").value;
  const errBox = $("predictError");
  const outBox = $("predictOutput");

  errBox.classList.add("hidden");
  outBox.classList.add("hidden");

  $("btnPredict").disabled = true;
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, description, model })
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      errBox.textContent = data.message || "Errore durante la classificazione.";
      errBox.classList.remove("hidden");
      return;
    }

    const cards = [renderPredictionCard(`Solo titolo (${data.model})`, data.title_prediction)];
    const diffBanner = $("diffBanner");
    if (data.full_text_prediction) {
      cards.push(renderPredictionCard(`Testo completo (${data.model})`, data.full_text_prediction));
      diffBanner.classList.remove("hidden", "same", "changed");
      if (data.prediction_changed) {
        diffBanner.classList.add("changed");
        diffBanner.textContent = `La descrizione ha CAMBIATO la classe: ${data.title_prediction.predicted_class} → ${data.full_text_prediction.predicted_class}`;
      } else {
        diffBanner.classList.add("same");
        diffBanner.textContent = `La descrizione CONFERMA la classe predetta dal titolo: ${data.full_text_prediction.predicted_class}`;
      }
    } else {
      diffBanner.classList.add("hidden");
    }

    $("predictionGrid").innerHTML = cards.join("");
    outBox.classList.remove("hidden");
  } finally {
    $("btnPredict").disabled = !modelsReady;
  }
}

function fmtNum(v) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(4) : "—";
}

function fmtDelta(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  const sign = n >= 0 ? "+" : "";
  return `${sign}${(n * 100).toFixed(2)} pp`;
}

function selectFigure(name, figures) {
  activeFigure = name;
  const tabs = $("figureTabs");
  tabs.innerHTML = figures
    .map(
      (f) =>
        `<button type="button" class="fig-tab ${f === activeFigure ? "active" : ""}" data-fig="${f}">${FIGURE_LABELS[f] || f}</button>`
    )
    .join("");
  tabs.querySelectorAll(".fig-tab").forEach((btn) => {
    btn.addEventListener("click", () => selectFigure(btn.dataset.fig, figures));
  });
  $("figureViewer").innerHTML = `<img src="/figures/${encodeURIComponent(activeFigure)}?t=${Date.now()}" alt="${FIGURE_LABELS[activeFigure] || activeFigure}">`;
}

async function loadResults() {
  const res = await fetch("/api/results");
  const data = await res.json();
  const tbody = $("metricsTable").querySelector("tbody");

  if (data.comparison && data.comparison.length > 0) {
    tbody.innerHTML = data.comparison
      .map(
        (r) => `
        <tr>
          <td><strong>${r.model}</strong></td>
          <td class="num">${fmtNum(r.title_accuracy)}</td>
          <td class="num">${fmtNum(r.title_f1_macro)}</td>
          <td class="num">${fmtNum(r.full_text_accuracy)}</td>
          <td class="num">${fmtNum(r.full_text_f1_macro)}</td>
          <td class="num delta-pos">${fmtDelta(r.delta_f1_macro)}</td>
        </tr>`
      )
      .join("");
  } else {
    tbody.innerHTML = `<tr><td colspan="6" class="muted center">Nessun risultato disponibile. Esegui l'allenamento.</td></tr>`;
  }

  if (data.figures && data.figures.length > 0) {
    const preferredOrder = Object.keys(FIGURE_LABELS);
    const sorted = [...data.figures].sort((a, b) => {
      const ia = preferredOrder.indexOf(a);
      const ib = preferredOrder.indexOf(b);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });
    const chosen = activeFigure && sorted.includes(activeFigure) ? activeFigure : sorted[0];
    selectFigure(chosen, sorted);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  $("btnDownload").addEventListener("click", startDownload);
  $("btnTrain").addEventListener("click", startTraining);
  $("predictForm").addEventListener("submit", handlePredict);

  document.querySelectorAll("[data-example]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const ex = EXAMPLES[btn.dataset.example];
      if (!ex) return;
      $("inputTitle").value = ex.title;
      $("inputDesc").value = ex.description;
    });
  });

  fetchStatus();
  loadResults();
});
