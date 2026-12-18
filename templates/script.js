"use strict";

/* =========================================================
   Churn Signal dashboard
   ========================================================= */

// Server ma thi /app/ par khole to same origin. file:// thi khole to API port 8000 par.
const API_BASE = location.protocol === "file:" ? "http://127.0.0.1:8000" : "";
const MLFLOW_URL = "http://127.0.0.1:5000";

const state = { health: null, healthLoading: false, timer: null };

/* ---------- small helpers ---------- */
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const fmt = (n, d = 3) => (typeof n === "number" && Number.isFinite(n) ? n.toFixed(d) : "-");

function formatDate(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return Number.isNaN(d.getTime())
    ? ""
    : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

function toast(message, kind = "info") {
  const box = $("#toasts");
  const node = document.createElement("div");
  node.className = "toast";
  node.dataset.kind = kind;
  node.textContent = message;
  box.appendChild(node);
  setTimeout(() => node.remove(), 5500);
}

class ApiError extends Error {
  constructor(message, status = 0, body = null) {
    super(message);
    this.status = status;
    this.body = body;
  }
}

function extractMessage(body, status) {
  const detail = body && body.detail;
  if (Array.isArray(detail)) {
    // FastAPI 422 validation errors
    return detail
      .map((d) => `${(d.loc || []).slice(1).join(".") || "input"}: ${d.msg}`)
      .join("; ");
  }
  if (detail && typeof detail === "object") return detail.message || "Request failed.";
  if (typeof detail === "string") return detail;
  return `Request failed (HTTP ${status}).`;
}

async function api(path, options) {
  let res;
  try {
    res = await fetch(API_BASE + path, options);
  } catch {
    throw new ApiError("Cannot reach the API. Check that the server is running on port 8000.");
  }
  let body = null;
  try {
    body = await res.json();
  } catch {
    /* response without JSON body */
  }
  if (!res.ok) throw new ApiError(extractMessage(body, res.status), res.status, body);
  return body;
}

function setBusy(btn, busy, label) {
  if (busy) {
    btn.dataset.label = btn.textContent;
    btn.textContent = label;
    btn.disabled = true;
  } else {
    btn.textContent = btn.dataset.label || btn.textContent;
    btn.disabled = false;
  }
}

/* =========================================================
   Router
   ========================================================= */
const VIEWS = {
  health: "Model health",
  predict: "Predict churn",
  retrain: "Retrain model",
};

function route() {
  const requested = location.hash.replace("#", "");
  const view = VIEWS[requested] ? requested : "health";

  $$(".view").forEach((v) => (v.hidden = v.id !== `view-${view}`));
  $$(".nav a").forEach((a) => a.setAttribute("aria-current", a.dataset.view === view ? "page" : "false"));
  document.title = `${VIEWS[view]} | Churn Signal`;

  if (view === "health" && !state.health) loadHealth();
}

/* =========================================================
   API status
   ========================================================= */
async function checkApi() {
  const box = $("#apiStatus");
  try {
    const res = await fetch(API_BASE + "/openapi.json", { cache: "no-store" });
    box.dataset.state = res.ok ? "online" : "offline";
    $("#apiStatusText").textContent = res.ok ? "API online" : "API error";
  } catch {
    box.dataset.state = "offline";
    $("#apiStatusText").textContent = "API offline";
  }
}

/* =========================================================
   Model health
   ========================================================= */
const KPIS = [
  { key: "accuracy", label: "Accuracy", hint: "Correct predictions overall" },
  { key: "precision", label: "Precision", hint: "Flagged leavers who really left" },
  { key: "recall", label: "Recall", hint: "Real leavers the model caught" },
  { key: "f1_score", label: "F1 score", hint: "Balance of precision and recall" },
  { key: "roc_auc_score", label: "ROC AUC", hint: "Ranking leavers above stayers" },
];

const HYPER_LABELS = {
  learning_rate: "Learning rate",
  max_depth: "Max depth",
  n_estimators: "Trees",
  subsample: "Row subsample",
  colsample_bytree: "Column sample",
};

async function loadHealth(quiet = false) {
  if (state.healthLoading) return;
  state.healthLoading = true;

  const body = $("#healthBody");
  if (!quiet || !state.health) body.innerHTML = '<div class="skeleton"></div><div class="skeleton"></div>';

  const btn = $("#refreshHealth");
  btn.disabled = true;

  try {
    const data = await api("/model/health");
    state.health = data;
    renderHealth(data);
  } catch (err) {
    state.health = null;
    $("#healthPill").hidden = true;
    $("#healthStamp").textContent = "";
    body.innerHTML = `
      <div class="panel empty">
        <h2>Could not load model health</h2>
        <p>${esc(err.message)}</p>
        <button class="btn btn-primary" type="button" id="retryHealth">Try again</button>
      </div>`;
    $("#retryHealth").addEventListener("click", () => loadHealth());
  } finally {
    state.healthLoading = false;
    btn.disabled = false;
  }
}

function renderHealth(d) {
  const body = $("#healthBody");
  const pill = $("#healthPill");
  const rep = d.evaluation_report;

  $("#healthStamp").textContent = d.last_evaluated_at ? `Evaluated ${formatDate(d.last_evaluated_at)}` : "";

  if (d.status === "not_trained") {
    pill.hidden = false;
    pill.dataset.kind = "empty";
    pill.textContent = "No model yet";
    body.innerHTML = `
      <div class="panel empty">
        <h2>No trained model yet</h2>
        <p>Run retraining once. It creates the evaluation report, charts and classification table shown here.</p>
        <a class="btn btn-primary" href="#retrain">Go to retraining</a>
      </div>`;
    return;
  }

  pill.hidden = false;
  if (d.status === "partial") {
    pill.dataset.kind = "partial";
    pill.textContent = `${d.missing.length} ${d.missing.length === 1 ? "item" : "items"} missing`;
  } else {
    pill.dataset.kind = "ready";
    pill.textContent = "Model ready";
  }

  body.innerHTML = `
    <div class="stack">
      ${rep ? kpiRibbon(rep) : ""}
      <div class="grid-2">
        ${confusionPanel(d)}
        ${importancePanel(d)}
      </div>
      ${reportPanel(d.classification_report)}
      ${rep ? setupPanel(rep) : ""}
    </div>`;
}

function kpiTile(label, value, hint, { sub = "", barValue = value } = {}) {
  const width = Math.max(0, Math.min(1, Number(barValue) || 0)) * 100;
  return `
    <div class="kpi">
      <span class="kpi-label">${esc(label)}</span>
      <strong class="kpi-value">${fmt(value)}${sub ? `<small>${esc(sub)}</small>` : ""}</strong>
      <span class="kpi-hint">${esc(hint)}</span>
      <span class="kpi-bar"><i style="width:${width.toFixed(1)}%"></i></span>
    </div>`;
}

function kpiRibbon(rep) {
  const m = rep.classification_metrics || {};
  const cv = rep.cross_validation || {};
  const tiles = KPIS.map((k) => kpiTile(k.label, m[k.key], k.hint)).join("");
  const cvTile = kpiTile("Cross-validated F1", cv.cv_mean_score, "Average across training folds", {
    sub: `± ${fmt(cv.cv_std_score)}`,
  });
  return `<div class="ribbon">${tiles}${cvTile}</div>`;
}

function figure(key, src, alt) {
  return `
    <button class="figure" type="button" data-zoom="${key}" aria-label="Enlarge: ${esc(alt)}">
      <img src="${src}" alt="${esc(alt)}">
    </button>
    <p class="figure-hint">Click the image to enlarge.</p>`;
}

function placeholder(text) {
  return `<div class="placeholder"><p>${esc(text)}</p></div>`;
}

function confusionPanel(d) {
  const cm = d.evaluation_report && d.evaluation_report.confusion_matrix;
  const img = d.confusion_matrix_image
    ? figure("confusion_matrix_image", d.confusion_matrix_image, "Confusion matrix heatmap for the test set")
    : placeholder("The confusion matrix image was not found. Evaluation creates it.");

  return `
    <section class="panel">
      <div class="panel-head">
        <h2>Confusion matrix</h2>
        <p>Test predictions compared with what customers actually did.</p>
      </div>
      ${img}
      ${cm ? confusionGrid(cm) : ""}
    </section>`;
}

function confusionGrid(cm) {
  const tn = Number(cm.true_negative) || 0;
  const fp = Number(cm.false_positive) || 0;
  const fn = Number(cm.false_negative) || 0;
  const tp = Number(cm.true_positive) || 0;
  const total = tn + fp + fn + tp || 1;
  const cell = (n, ok) =>
    `<div class="cm-cell ${ok ? "ok" : "bad"}"><strong>${n.toLocaleString()}</strong><span>${((n / total) * 100).toFixed(1)}% of test set</span></div>`;

  return `
    <div class="cm">
      <span></span><span class="cm-h">Predicted to stay</span><span class="cm-h">Predicted to leave</span>
      <span class="cm-r">Actually stayed</span>${cell(tn, true)}${cell(fp, false)}
      <span class="cm-r">Actually left</span>${cell(fn, false)}${cell(tp, true)}
    </div>`;
}

function importancePanel(d) {
  const img = d.feature_importance_image
    ? figure("feature_importance_image", d.feature_importance_image, "Bar chart of the top 20 most important features")
    : placeholder("The feature importance image was not found. Evaluation creates it.");

  return `
    <section class="panel">
      <div class="panel-head">
        <h2>Top important features</h2>
        <p>The inputs that influence the model's predictions the most.</p>
      </div>
      ${img}
    </section>`;
}

const CLASS_NAMES = { "0": "stayed", "1": "churned" };
const SUMMARY_ROWS = new Set(["accuracy", "macro avg", "weighted avg"]);

function reportPanel(rep) {
  let inner;

  if (!rep || !rep.rows || !rep.rows.length) {
    inner = placeholder("The classification report was not found. Evaluation creates it.");
  } else {
    const cols = rep.columns.filter((c) => c !== "class");
    let summaryStarted = false;

    const head = cols.map((c) => `<th scope="col">${esc(c)}</th>`).join("");
    const rows = rep.rows
      .map((r) => {
        const label = String(r.class);
        const isSummary = SUMMARY_ROWS.has(label);
        let cls = "";
        if (isSummary && !summaryStarted) {
          cls = "summary-start";
          summaryStarted = true;
        }
        const tag = CLASS_NAMES[label] ? `<span class="tag">${CLASS_NAMES[label]}</span>` : "";
        const cells = cols
          .map((c) => {
            const v = r[c];
            if (v === null || v === undefined) return "<td></td>";
            if (c === "support") return `<td>${Math.round(v).toLocaleString()}</td>`;
            return `<td class="heat" style="--v:${Number(v).toFixed(3)}">${fmt(Number(v))}</td>`;
          })
          .join("");
        return `<tr class="${cls}"><th scope="row"><span class="idx">${esc(label)}</span>${tag}</th>${cells}</tr>`;
      })
      .join("");

    inner = `
      <div class="table-wrap">
        <table class="df">
          <thead><tr><th scope="col"></th>${head}</tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <p class="df-caption">${rep.rows.length} rows × ${cols.length} columns</p>`;
  }

  return `
    <section class="panel">
      <div class="panel-head">
        <h2>Classification report</h2>
        <p>Precision, recall and F1 for each class on the test set. Support is the number of customers.</p>
      </div>
      ${inner}
    </section>`;
}

function dlRows(pairs) {
  return `<dl>${pairs
    .map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`)
    .join("")}</dl>`;
}

function setupPanel(rep) {
  const info = rep.model_info || {};
  const ds = rep.dataset_info || {};
  const hp = rep.hyperparameters || {};
  const cv = rep.cross_validation || {};
  const features = Array.isArray(ds.num_features) ? ds.num_features.length : ds.num_features;

  const model = dlRows([
    ["Algorithm", info.model_name ?? "-"],
    ["Training rows", ds.train_samples?.toLocaleString?.() ?? "-"],
    ["Test rows", ds.test_samples?.toLocaleString?.() ?? "-"],
    ["Features after encoding", features ?? "-"],
    ["SMOTE sampling ratio", ds.sampling_strategy ?? "-"],
  ]);

  const params = dlRows(Object.entries(hp).map(([k, v]) => [HYPER_LABELS[k] || k, v]));

  const validation = dlRows([
    ["Mean F1", fmt(cv.cv_mean_score)],
    ["Standard deviation", fmt(cv.cv_std_score)],
    ["Folds", 5],
  ]);

  return `
    <section class="panel">
      <div class="panel-head">
        <h2>Training setup</h2>
        <p>What this model was trained on and how it was configured.</p>
      </div>
      <div class="setup">
        <div><h3>Model and data</h3>${model}</div>
        <div><h3>Hyperparameters</h3>${params}</div>
        <div><h3>Cross-validation</h3>${validation}</div>
      </div>
    </section>`;
}

/* ---------- lightbox ---------- */
function initLightbox() {
  const dialog = $("#lightbox");
  const img = $("img", dialog);

  document.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-zoom]");
    if (!btn || !state.health) return;
    const src = state.health[btn.dataset.zoom];
    if (!src) return;
    img.src = src;
    img.alt = $("img", btn).alt;
    dialog.showModal();
  });

  $(".lightbox-close", dialog).addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) dialog.close();
  });
}

/* =========================================================
   Predict
   ========================================================= */
const YES_NO = ["Yes", "No"];
const NO_INTERNET = "No internet service";
const NO_PHONE = "No phone service";
const SERVICE_OPTIONS = ["Yes", "No", NO_INTERNET];

const FIELD_GROUPS = [
  {
    title: "Customer",
    fields: [
      { name: "Gender", label: "Gender", options: ["Female", "Male"] },
      { name: "SeniorCitizen", label: "Senior citizen", numeric: true, options: [{ value: 0, label: "No" }, { value: 1, label: "Yes" }] },
      { name: "Partner", label: "Has a partner", options: YES_NO },
      { name: "Dependents", label: "Has dependents", options: YES_NO },
    ],
  },
  {
    title: "Account and billing",
    fields: [
      { name: "Tenure", label: "Tenure (months)", type: "number", min: 0, step: 1, placeholder: "e.g. 12", integer: true },
      { name: "Contract", label: "Contract", options: ["Monthly", "One year", "Two year"] },
      { name: "PaperlessBilling", label: "Paperless billing", options: YES_NO },
      { name: "PaymentMethod", label: "Payment method", options: ["Manual", "Bank transfer (automatic)", "Credit card (automatic)"] },
      { name: "MonthlyCharges", label: "Monthly charges", type: "number", min: 0, step: "0.01", placeholder: "e.g. 70.50" },
      { name: "TotalCharges", label: "Total charges", type: "number", min: 0, step: "0.01", placeholder: "e.g. 846.00" },
    ],
  },
  {
    title: "Services",
    fields: [
      { name: "PhoneService", label: "Phone service", options: YES_NO },
      { name: "MultipleLines", label: "Multiple lines", options: ["No", "Yes", NO_PHONE] },
      { name: "InternetService", label: "Internet service", options: ["Fiber optic", "DSL", "No"] },
      { name: "OnlineSecurity", label: "Online security", options: SERVICE_OPTIONS },
      { name: "OnlineBackup", label: "Online backup", options: SERVICE_OPTIONS },
      { name: "DeviceProtection", label: "Device protection", options: SERVICE_OPTIONS },
      { name: "TechSupport", label: "Tech support", options: SERVICE_OPTIONS },
      { name: "StreamingTV", label: "Streaming TV", options: SERVICE_OPTIONS },
      { name: "StreamingMovies", label: "Streaming movies", options: SERVICE_OPTIONS },
    ],
  },
];

const ALL_FIELDS = FIELD_GROUPS.flatMap((g) => g.fields);

// Jyare koi service na hoy tyare dependent fields automatic lock thay (invalid combination na bane)
const DEPENDENCIES = [
  { when: "PhoneService", equals: "No", value: NO_PHONE, targets: ["MultipleLines"] },
  {
    when: "InternetService",
    equals: "No",
    value: NO_INTERNET,
    targets: ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"],
  },
];

const SAMPLES = {
  risk: {
    Gender: "Female", SeniorCitizen: 0, Partner: "No", Dependents: "No", Tenure: 3,
    PhoneService: "Yes", MultipleLines: "No", InternetService: "Fiber optic",
    OnlineSecurity: "No", OnlineBackup: "No", DeviceProtection: "No", TechSupport: "No",
    StreamingTV: "Yes", StreamingMovies: "Yes", Contract: "Monthly", PaperlessBilling: "Yes",
    PaymentMethod: "Manual", MonthlyCharges: 95.7, TotalCharges: 287.1,
  },
  loyal: {
    Gender: "Male", SeniorCitizen: 0, Partner: "Yes", Dependents: "Yes", Tenure: 60,
    PhoneService: "Yes", MultipleLines: "Yes", InternetService: "DSL",
    OnlineSecurity: "Yes", OnlineBackup: "Yes", DeviceProtection: "Yes", TechSupport: "Yes",
    StreamingTV: "No", StreamingMovies: "No", Contract: "Two year", PaperlessBilling: "No",
    PaymentMethod: "Bank transfer (automatic)", MonthlyCharges: 65, TotalCharges: 3900,
  },
};

function buildForm() {
  const root = $("#formFields");

  root.innerHTML = FIELD_GROUPS.map((g) => {
    const fields = g.fields
      .map((f) => {
        const id = `f-${f.name}`;
        let control;

        if (f.type === "number") {
          control = `<input id="${id}" name="${f.name}" type="number" inputmode="decimal"
            min="${f.min}" step="${f.step}" placeholder="${esc(f.placeholder)}"
            aria-describedby="err-${f.name}">`;
        } else {
          const opts = f.options
            .map((o) => {
              const value = typeof o === "object" ? o.value : o;
              const label = typeof o === "object" ? o.label : o;
              return `<option value="${esc(value)}">${esc(label)}</option>`;
            })
            .join("");
          control = `<select id="${id}" name="${f.name}">${opts}</select>`;
        }

        return `
          <div class="field">
            <label for="${id}">${esc(f.label)}</label>
            ${control}
            <p class="error" id="err-${f.name}" hidden></p>
          </div>`;
      })
      .join("");

    return `<fieldset class="group"><legend>${esc(g.title)}</legend><div class="fields">${fields}</div></fieldset>`;
  }).join("");

  const form = $("#predictForm");

  DEPENDENCIES.forEach((dep) => form.elements[dep.when].addEventListener("change", applyDependencies));
  form.addEventListener("submit", onPredict);
  $("#clearForm").addEventListener("click", () => {
    form.reset();
    clearErrors();
    applyDependencies();
    resetResult();
  });

  $$("[data-sample]").forEach((b) => b.addEventListener("click", () => loadSample(b.dataset.sample)));

  applyDependencies();
}

function applyDependencies() {
  const form = $("#predictForm");

  DEPENDENCIES.forEach((dep) => {
    const forced = form.elements[dep.when].value === dep.equals;

    dep.targets.forEach((name) => {
      const sel = form.elements[name];
      const special = [...sel.options].find((o) => o.value === dep.value);

      if (special) special.disabled = !forced;

      if (forced) {
        sel.value = dep.value;
        sel.disabled = true;
        sel.title = "Set automatically because the customer has no such service.";
      } else {
        sel.disabled = false;
        sel.title = "";
        if (sel.value === dep.value) sel.value = "No";
      }
    });
  });
}

function loadSample(key) {
  const form = $("#predictForm");
  const sample = SAMPLES[key];

  // pehla switch fields (PhoneService / InternetService), pachhi baki
  DEPENDENCIES.forEach((dep) => (form.elements[dep.when].value = sample[dep.when]));
  applyDependencies();

  ALL_FIELDS.forEach((f) => {
    const el = form.elements[f.name];
    if (!el.disabled) el.value = sample[f.name];
  });

  clearErrors();
  toast(key === "risk" ? "Loaded an at-risk example." : "Loaded a loyal customer example.");
}

function clearErrors() {
  $$(".field .error").forEach((p) => {
    p.hidden = true;
    p.textContent = "";
  });
  $$(".field [aria-invalid]").forEach((el) => el.removeAttribute("aria-invalid"));
}

function collectPayload() {
  const form = $("#predictForm");
  clearErrors();

  const payload = {};
  let firstInvalid = null;

  ALL_FIELDS.forEach((f) => {
    const el = form.elements[f.name];

    if (f.type === "number") {
      const raw = el.value.trim();
      const num = Number(raw);
      const valid = raw !== "" && Number.isFinite(num) && num >= 0 && (!f.integer || Number.isInteger(num));

      if (!valid) {
        const msg = f.integer ? "Enter a whole number of months, 0 or more." : "Enter an amount, 0 or more.";
        const p = $(`#err-${f.name}`);
        p.textContent = msg;
        p.hidden = false;
        el.setAttribute("aria-invalid", "true");
        firstInvalid = firstInvalid || el;
      }
      payload[f.name] = num;
    } else {
      payload[f.name] = f.numeric ? Number(el.value) : el.value;
    }
  });

  if (firstInvalid) {
    firstInvalid.focus();
    return null;
  }
  return payload;
}

async function onPredict(e) {
  e.preventDefault();

  const payload = collectPayload();
  if (!payload) return;

  const btn = $("#predictBtn");
  setBusy(btn, true, "Predicting");

  try {
    const res = await api("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderResult(res);
  } catch (err) {
    renderResultError(err.message);
    toast(err.message, "error");
  } finally {
    setBusy(btn, false);
  }
}

/* ---------- prediction result ---------- */
function riskFor(p) {
  if (p < 0.15) return { bars: 5, level: "low", label: "Low churn risk", advice: "Strong connection. No retention action needed right now." };
  if (p < 0.3) return { bars: 4, level: "low", label: "Low churn risk", advice: "Healthy connection. Keep the service quality steady." };
  if (p < 0.5) return { bars: 3, level: "medium", label: "Medium churn risk", advice: "Mixed signal. A check-in or a plan review could help." };
  if (p < 0.75) return { bars: 2, level: "high", label: "High churn risk", advice: "Weak signal. Consider a retention offer, such as a discount for a longer contract." };
  return { bars: 1, level: "high", label: "High churn risk", advice: "Very weak signal. This customer needs attention soon." };
}

function setMeter(bars, level) {
  const meter = $("#meter");
  meter.dataset.level = level || "";
  meter.classList.remove("animate");
  $$("i", meter).forEach((i) => i.classList.remove("on"));

  if (!bars) return;

  // pehla bars khali, pachhi ek frame pachhi fill (animation dekhay)
  requestAnimationFrame(() => {
    meter.classList.add("animate");
    $$("i", meter).forEach((i, idx) => i.classList.toggle("on", idx < bars));
  });
}

function renderResult(res) {
  const pct = res.probability * 100;
  const risk = riskFor(res.probability);

  setMeter(risk.bars, risk.level);

  $("#resultText").innerHTML = `
    <p class="verdict">${res.prediction === 1 ? "Likely to leave" : "Likely to stay"}</p>
    <p class="risk" data-level="${risk.level}">${risk.label}</p>

    <div class="prob">
      <strong>${pct.toFixed(1)}%</strong>
      <span>churn probability</span>
    </div>
    <div class="track" role="img" aria-label="Churn probability ${pct.toFixed(1)} percent">
      <span class="fill" style="width:${pct.toFixed(1)}%"></span>
      <span class="tick"></span>
    </div>
    <p class="track-note">The model flags churn above 50%.</p>

    <p class="advice">${esc(risk.advice)}</p>
    <p class="saved">This prediction is saved and used the next time you retrain.</p>`;
}

function renderResultError(message) {
  setMeter(0);
  $("#resultText").innerHTML = `<p class="error-text">${esc(message)}</p>`;
}

function resetResult() {
  setMeter(0);
  $("#resultText").innerHTML =
    '<p class="muted">Run a prediction to see how strongly this customer is likely to stay connected.</p>';
}

/* =========================================================
   Retrain
   ========================================================= */
const STEPS = [
  { key: "ingestion", title: "Combine the data", text: "Raw CSV plus the predictions saved in the database." },
  { key: "validation", title: "Validate the data", text: "Count nulls and duplicates and write a report." },
  { key: "transformation", title: "Prepare features", text: "Clean, scale, encode and split into train and test sets." },
  { key: "training", title: "Train the model", text: "Fit the SMOTE and XGBoost pipeline." },
  { key: "evaluation", title: "Evaluate", text: "Score the test set, save reports and charts, log to MLflow." },
  { key: "registry", title: "Register if better", text: "Add a new MLflow version only when F1 and ROC AUC do not drop." },
];

function renderStages(states = {}) {
  $("#stageList").innerHTML = STEPS.map(
    (s, i) => `
      <li data-step="${s.key}" data-state="${states[s.key] || "idle"}">
        <span class="marker">${i + 1}</span>
        <div>
          <span class="stage-title">${esc(s.title)}</span>
          <span class="stage-text">${esc(s.text)}</span>
        </div>
      </li>`
  ).join("");
}

function showNotice(kind, title, text, extraHtml = "") {
  $("#runNotice").innerHTML = `
    <div class="notice" data-kind="${kind}" role="status">
      <strong>${esc(title)}</strong>
      <span>${esc(text)}</span>
      ${extraHtml}
    </div>`;
}

function detailsHtml(text) {
  if (!text) return "";
  return `<details><summary>Technical details</summary><pre>${esc(text)}</pre></details>`;
}

function startTimer() {
  const el = $("#trainTimer");
  const t0 = Date.now();
  el.hidden = false;
  const tick = () => {
    const s = Math.floor((Date.now() - t0) / 1000);
    el.textContent = `Running for ${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  };
  tick();
  state.timer = setInterval(tick, 1000);
}

function stopTimer() {
  clearInterval(state.timer);
  state.timer = null;
}

async function runRetrain() {
  const btn = $("#trainBtn");
  const panel = $("#runPanel");

  renderStages();
  $("#runNotice").innerHTML = "";
  panel.dataset.running = "true";
  setBusy(btn, true, "Retraining");
  startTimer();

  try {
    const res = await api("/train", { method: "POST" });
    const done = Object.keys(res.steps || {});

    if (res.status === "rejected") {
      const states = Object.fromEntries(done.map((k) => [k, "done"]));
      states.registry = "held";
      renderStages(states);
      showNotice("warn", "New model not registered", res.message, detailsHtml(res.detail));
      toast("Retraining finished. The current model was kept.");
    } else {
      renderStages(Object.fromEntries(STEPS.map((s) => [s.key, "done"])));
      showNotice(
        "success",
        "Retraining complete",
        "The new model is registered and now used for predictions.",
        '<p><a href="#health">View model health</a></p>'
      );
      toast("Retraining complete.");
    }

    state.health = null;   // health page next time fresh load thase
  } catch (err) {
    const detail = err.body && err.body.detail;
    const completed = detail && Array.isArray(detail.completed_steps) ? detail.completed_steps : null;

    if (completed) {
      const states = Object.fromEntries(completed.map((k) => [k, "done"]));
      const failed = STEPS.find((s) => !completed.includes(s.key));
      if (failed) states[failed.key] = "failed";
      renderStages(states);
    }

    const msg =
      err.status === 409 ? err.message : "Retraining failed. The previous model and reports were restored.";
    showNotice("error", err.status === 409 ? "Already running" : "Retraining failed", msg, detailsHtml(err.status === 409 ? "" : err.message));
    toast(err.status === 409 ? err.message : "Retraining failed.", "error");
  } finally {
    stopTimer();
    $("#trainTimer").hidden = true;
    panel.dataset.running = "false";
    setBusy(btn, false);
  }
}

/* =========================================================
   Init
   ========================================================= */
document.addEventListener("DOMContentLoaded", () => {
  $("#docsLink").href = API_BASE + "/docs";
  $("#mlflowLink").href = MLFLOW_URL;

  buildForm();
  renderStages();
  initLightbox();

  $("#refreshHealth").addEventListener("click", () => loadHealth());
  $("#trainBtn").addEventListener("click", runRetrain);

  window.addEventListener("hashchange", route);
  route();

  checkApi();
  setInterval(checkApi, 30000);
});
