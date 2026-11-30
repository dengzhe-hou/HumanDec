"use strict";

const repoUrl = "https://github.com/dengzhe-hou/HumanDec";
const previewProtocol = "external/low-pass/source_nonoverlap";
const metricKeys = ["nll", "kappa", "wrong_label", "accuracy"];
const modelNames = {
  qwen: "Qwen3.5-4B",
  intern: "Intern-Decision-4B",
  lfm: "LFM2.5-VL-3B",
  d1: "d1-3B",
};
const targetNames = {
  human: "Human choices",
  correct: "Correct labels",
  untrained: "Unadapted",
  unadapted: "Unadapted",
  class_average: "Class average",
  distillation: "Teacher",
  shuffled: "Shuffled",
};

const byId = (id) => document.getElementById(id);
const filters = ["protocol-filter", "cohort-filter", "target-filter", "model-filter", "seed-filter", "case-search"];
let rows = [];
let community = [];
let shown = [];
let limit = 50;
let sortKey = "nll";
let ascending = true;
let previewTarget = "human";

function protocolLabel(protocol) {
  if (protocol === "within16h/test") return "Within ImageNet16H / held-out sources";
  return protocol
    .replace("internal/", "Source holdout / ")
    .replace("external/", "ImageNet16H / ")
    .replace("history/", "Observer history / ")
    .replaceAll("uniform-noise", "uniform noise")
    .replace("/source_nonoverlap", " / source-nonoverlapping")
    .replace("/full", " / full");
}

function metric(value, key) {
  if (value == null) return "NA";
  return key === "nll" || key === "kappa" ? value.toFixed(3) : (100 * value).toFixed(1);
}

function addCell(row, value, className = "") {
  const cell = document.createElement("td");
  cell.className = className;
  cell.textContent = value;
  row.append(cell);
  return cell;
}

function addOption(select, value, label) {
  const option = document.createElement("option");
  option.value = value;
  option.textContent = label;
  select.append(option);
}

function renderPreview() {
  const cases = rows.filter((row) => row.core && row.protocol === previewProtocol && row.seed === 0 && row.target === previewTarget);
  cases.sort((left, right) => left.nll - right.nll);
  const body = byId("hero-results");
  body.replaceChildren();
  for (const [rank, record] of cases.entries()) {
    const row = document.createElement("tr");
    addCell(row, String(rank + 1));
    addCell(row, modelNames[record.model] ?? record.model);
    addCell(row, metric(record.nll, "nll"), "num");
    body.append(row);
  }
}

function renderCommunity() {
  const protocol = byId("protocol-filter").value;
  const selected = community.filter((entry) => entry.protocol === protocol);
  selected.sort((left, right) => (left.metrics.nll ?? Infinity) - (right.metrics.nll ?? Infinity));
  const body = byId("community-body");
  body.replaceChildren();
  for (const entry of selected) {
    const row = document.createElement("tr");
    addCell(row, entry.model);
    addCell(row, protocolLabel(entry.protocol));
    addCell(row, targetNames[entry.supervision] ?? entry.supervision);
    addCell(row, entry.seed == null ? "Shared" : String(entry.seed));
    for (const key of metricKeys) addCell(row, metric(entry.metrics[key], key), "num");
    const link = document.createElement("a");
    link.href = entry.report_path?.startsWith("docs/community/")
      ? repoUrl + "/blob/main/" + entry.report_path.split("/").map(encodeURIComponent).join("/")
      : repoUrl + "/tree/main/docs/community";
    link.textContent = "Submission";
    addCell(row, "").append(link);
    body.append(row);
  }
  byId("community-table").hidden = selected.length === 0;
  byId("community-status").textContent = selected.length
    ? selected.length + " reviewed contributions for this protocol"
    : "Reviewed contributions appear here after merge.";
}

function sortableValue(row) {
  return sortKey === "kappa" && row.extension ? null : row[sortKey];
}

function compare(left, right) {
  const a = sortableValue(left), b = sortableValue(right);
  if (a == null) return b == null ? 0 : 1;
  if (b == null) return -1;
  const difference = typeof a === "number" && typeof b === "number" ? a - b : String(a).localeCompare(String(b));
  return ascending ? difference : -difference;
}

function renderResults() {
  const [protocol, cohort, target, model, seed, search] = filters.map((id) => byId(id).value);
  const query = search.trim().toLowerCase();
  shown = rows.filter((row) =>
    row.protocol === protocol &&
    (cohort === "all" || row.core || row.extension) &&
    (target === "all" || row.target === target) &&
    (model === "all" || row.model === model) &&
    (seed === "all" || (seed === "none" && row.seed == null) || String(row.seed) === seed) &&
    (!query || [row.case_id, modelNames[row.model], targetNames[row.target]].join(" ").toLowerCase().includes(query))
  ).sort(compare);

  const body = byId("results-body");
  body.replaceChildren();
  for (const record of shown.slice(0, limit)) {
    const row = document.createElement("tr");
    const modelCell = addCell(row, modelNames[record.model] ?? record.model);
    const caseId = document.createElement("span");
    caseId.className = "case-id";
    caseId.textContent = record.case_id;
    modelCell.append(caseId);
    const targetClass = record.target === "human" || record.target === "correct" ? "target-" + record.target : "";
    addCell(row, targetNames[record.target] ?? record.target, targetClass);
    addCell(row, record.seed == null ? "Shared" : String(record.seed));
    for (const key of metricKeys) {
      addCell(row, record.extension && key === "kappa" ? "NR" : metric(record[key], key), "num");
    }
    body.append(row);
  }
  if (!shown.length) {
    const row = document.createElement("tr");
    addCell(row, "No cases match. Try another model, supervision target or case group.").colSpan = 7;
    body.append(row);
  }

  byId("result-count").textContent = shown.length + " matching cases · " + Math.min(limit, shown.length) + " shown";
  byId("show-more").hidden = shown.length <= limit;
  byId("download-csv").disabled = !shown.length;
  byId("cohort-filter").disabled = protocol === "within16h/test";
  for (const button of document.querySelectorAll("[data-sort]")) {
    const header = button.closest("th");
    if (button.dataset.sort === sortKey) header.setAttribute("aria-sort", ascending ? "ascending" : "descending");
    else header.removeAttribute("aria-sort");
  }
  renderCommunity();
}

function selectResults(protocol, target = "all", seed = "all") {
  byId("protocol-filter").value = protocol;
  byId("cohort-filter").value = "core";
  byId("target-filter").value = target;
  byId("model-filter").value = "all";
  byId("seed-filter").value = seed;
  byId("case-search").value = "";
  sortKey = "nll";
  ascending = true;
  limit = 50;
  renderResults();
}

function downloadCsv() {
  const columns = ["case_id", "protocol", "model", "target", "seed", ...metricKeys];
  const escape = (value) => value == null ? "" : '"' + String(value).replaceAll('"', '""') + '"';
  const content = [columns.join(","), ...shown.map((row) =>
    columns.map((key) => escape(key === "kappa" && row.extension ? null : row[key])).join(",")
  )].join("\n");
  const link = document.createElement("a");
  const url = URL.createObjectURL(new Blob([content], {type: "text/csv;charset=utf-8"}));
  link.href = url;
  link.download = "humandec_" + byId("protocol-filter").value.replaceAll("/", "_") + ".csv";
  link.click();
  URL.revokeObjectURL(url);
}

async function loadCommunity() {
  try {
    const response = await fetch("https://raw.githubusercontent.com/dengzhe-hou/HumanDec/main/docs/community/results.json");
    if (!response.ok) throw new Error("HTTP " + response.status);
    community = (await response.json()).entries;
    renderCommunity();
  } catch (error) {
    byId("community-status").textContent = "Browse the community index on GitHub.";
    const link = document.createElement("a");
    link.href = repoUrl + "/tree/main/docs/community";
    link.textContent = " Community index";
    byId("community-status").append(link);
    console.warn("Could not load community contributions", error);
  }
}

for (const button of document.querySelectorAll("[data-copy]")) {
  button.addEventListener("click", async () => {
    const content = byId(button.dataset.copy);
    try {
      await navigator.clipboard.writeText(content.textContent);
      button.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(content);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
    }
  });
}

async function init() {
  try {
    const response = await fetch("data/cases.json");
    if (!response.ok) throw new Error("HTTP " + response.status);
    const data = await response.json();
    rows = data.cases;
    for (const protocol of data.protocols) addOption(byId("protocol-filter"), protocol, protocolLabel(protocol));
    for (const model of [...new Set(rows.map((row) => row.model))].sort()) {
      addOption(byId("model-filter"), model, modelNames[model] ?? model);
    }
    for (const id of filters) {
      byId(id).addEventListener(id === "case-search" ? "input" : "change", () => {
        limit = 50;
        renderResults();
      });
    }
    for (const button of document.querySelectorAll("[data-sort]")) {
      button.addEventListener("click", () => {
        const key = button.dataset.sort;
        ascending = key === sortKey ? !ascending : !["kappa", "wrong_label", "accuracy"].includes(key);
        sortKey = key;
        renderResults();
      });
    }
    for (const button of document.querySelectorAll("[data-preview-target]")) {
      button.addEventListener("click", () => {
        previewTarget = button.dataset.previewTarget;
        for (const candidate of document.querySelectorAll("[data-preview-target]")) {
          candidate.setAttribute("aria-pressed", String(candidate === button));
        }
        renderPreview();
      });
    }
    byId("open-preview-filter").addEventListener("click", () => selectResults(previewProtocol, previewTarget, "0"));
    byId("view-within").addEventListener("click", () => selectResults("within16h/test"));
    byId("show-more").addEventListener("click", () => {
      limit += 50;
      renderResults();
    });
    byId("download-csv").addEventListener("click", downloadCsv);
    selectResults(previewProtocol);
    renderPreview();
    await loadCommunity();
  } catch (error) {
    byId("result-count").textContent = "Reference results could not load. The numerical records are available in the repository.";
    byId("hero-results").querySelector("td").textContent = "Reference results could not load.";
    console.error(error);
  }
}

init();
