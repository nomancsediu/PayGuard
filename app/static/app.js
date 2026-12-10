// Fraud Detection frontend. All user/server text is set with textContent
// or createElement (never as raw HTML).

const themeToggle = document.getElementById("themeToggle");
function syncThemeButton() {
  const isDark = document.documentElement.dataset.theme === "dark";
  themeToggle.setAttribute("aria-pressed", String(isDark));
}
themeToggle.addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  syncThemeButton();
  try { localStorage.setItem("theme", next); } catch (e) {}
});
syncThemeButton();

const SAMPLES = [
  {
    label: "Sample 1 - TRANSFER with empty sender account",
    step: 1, type: "TRANSFER", amount: 181.0,
    nameOrig: "C1305486145", oldbalanceOrg: 181.0, newbalanceOrig: 0.0,
    nameDest: "C553264065", oldbalanceDest: 0.0, newbalanceDest: 0.0,
  },
  {
    label: "Sample 2 - PAYMENT to a merchant",
    step: 1, type: "PAYMENT", amount: 9839.64,
    nameOrig: "C1231006815", oldbalanceOrg: 170136.0, newbalanceOrig: 160296.36,
    nameDest: "M1979787155", oldbalanceDest: 0.0, newbalanceDest: 0.0,
  },
  {
    label: "Sample 3 - PAYMENT to a merchant (small)",
    step: 1, type: "PAYMENT", amount: 1864.28,
    nameOrig: "C1666544295", oldbalanceOrg: 21249.0, newbalanceOrig: 19384.72,
    nameDest: "M2044282225", oldbalanceDest: 0.0, newbalanceDest: 0.0,
  },
];

const el = (id) => document.getElementById(id);
const sampleSelect = el("sampleSelect");
for (const sample of SAMPLES) {
  const option = document.createElement("option");
  option.textContent = sample.label;
  sampleSelect.appendChild(option);
}

const FIELD_IDS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg",
  "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest"];

function fillSample(index) {
  const sample = SAMPLES[index];
  for (const id of FIELD_IDS) el(id).value = sample[id];
}
sampleSelect.addEventListener("change", () => fillSample(sampleSelect.selectedIndex));
fillSample(0);

const tabSingle = el("tabSingle");
const tabCsv = el("tabCsv");
function showTab(csvMode) {
  el("singlePanel").classList.toggle("hidden", csvMode);
  el("csvPanel").classList.toggle("hidden", !csvMode);
  tabSingle.classList.toggle("is-active", !csvMode);
  tabCsv.classList.toggle("is-active", csvMode);
}
tabSingle.addEventListener("click", () => showTab(false));
tabCsv.addEventListener("click", () => showTab(true));

function showError(id, message) {
  const box = el(id);
  box.textContent = message;
  box.hidden = !message;
}

function readInput() {
  return {
    step: parseInt(el("step").value, 10),
    type: el("type").value,
    amount: parseFloat(el("amount").value),
    nameOrig: el("nameOrig").value.trim(),
    oldbalanceOrg: parseFloat(el("oldbalanceOrg").value),
    newbalanceOrig: parseFloat(el("newbalanceOrig").value),
    nameDest: el("nameDest").value.trim(),
    oldbalanceDest: parseFloat(el("oldbalanceDest").value),
    newbalanceDest: parseFloat(el("newbalanceDest").value),
  };
}

const FEATURE_LABELS = {
  "pass__step": "Step (hour)",
  "num__oldbalance_org": "Sender old balance",
  "num__newbalance_orig": "Sender new balance",
  "num__newbalance_dest": "Receiver new balance",
  "num__diff_new_old_balance": "Sender balance change",
  "num__diff_new_old_destiny": "Receiver balance change",
  "cat__type_TRANSFER": "Type is TRANSFER",
  "cat__type_CASH_OUT": "Type is CASH_OUT",
  "cat__type_CASH_IN": "Type is CASH_IN",
  "cat__type_PAYMENT": "Type is PAYMENT",
  "cat__type_DEBIT": "Type is DEBIT",
};

function showReasons(reasons) {
  const list = el("topReasons");
  list.textContent = "";
  for (const reason of reasons) {
    const item = document.createElement("li");
    const increases = reason.shap_value >= 0;
    item.className = increases ? "positive" : "negative";
    const label = FEATURE_LABELS[reason.feature] || reason.feature;
    item.textContent =
      label + " — " + (increases ? "pushes risk up" : "pushes risk down") +
      " (" + (increases ? "+" : "") + reason.shap_value.toFixed(2) + ")";
    list.appendChild(item);
  }
}

async function predictSingle() {
  const data = readInput();
  if (!data.nameOrig || !data.nameDest || Number.isNaN(data.amount)) {
    showError("error", "Please fill all fields with valid numbers and names.");
    return;
  }
  showError("error", "");
  const btn = el("predictBtn");
  btn.disabled = true;
  btn.textContent = "Predicting...";
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    if (!response.ok) {
      showError("error", "Server error (" + response.status + ").");
      return;
    }
    const result = await response.json();
    const label = el("resultLabel");
    label.textContent = result.risk_level + " risk";
    label.className = "result-label level-" + result.risk_level.toLowerCase();
    el("riskFill").style.width = Math.round(result.risk_percent) + "%";
    el("riskText").textContent = "Risk score: " + result.risk_percent.toFixed(2) + "%";
    const advice = el("adviceText");
    advice.textContent =
      result.risk_level === "High"
        ? "High risk: verify the sender and receiver before approving this transaction."
        : result.risk_level === "Medium"
          ? "Some warning signs are present. Review the reasons below carefully."
          : "Looks normal: no strong fraud signal was found in these details.";
    advice.hidden = false;
    showReasons(result.top_reasons || []);
  } catch (error) {
    showError("error", "Could not connect to the server.");
  } finally {
    btn.disabled = false;
    btn.textContent = "Check fraud risk";
  }
}
el("predictBtn").addEventListener("click", predictSingle);

async function predictCsv() {
  const file = el("csvFile").files[0];
  if (!file) {
    showError("csvError", "Please choose a CSV file first.");
    return;
  }
  showError("csvError", "");
  const btn = el("csvBtn");
  btn.disabled = true;
  btn.textContent = "Analyzing...";
  try {
    const form = new FormData();
    form.append("file", file);
    const response = await fetch("/predict/csv", { method: "POST", body: form });
    const result = await response.json();
    if (!response.ok) {
      showError("csvError", result.detail || ("Server error (" + response.status + ")."));
      return;
    }
    el("statTotal").textContent = result.total_rows.toLocaleString();
    el("statFlagged").textContent = result.flagged_count.toLocaleString();
    el("statAmount").textContent = result.flagged_amount.toLocaleString(undefined, { maximumFractionDigits: 2 });

    const body = el("flaggedBody");
    body.textContent = "";
    for (const row of result.flagged_rows) {
      const tr = document.createElement("tr");
      for (const value of [row.row, row.step, row.type, row.amount, row.risk_percent]) {
        const td = document.createElement("td");
        td.textContent = String(value);
        tr.appendChild(td);
      }
      body.appendChild(tr);
    }
  } catch (error) {
    showError("csvError", "Could not connect to the server.");
  } finally {
    btn.disabled = false;
    btn.textContent = "Upload and analyze";
  }
}
el("csvBtn").addEventListener("click", predictCsv);
