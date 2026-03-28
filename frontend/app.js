const API_URL = "http://localhost:5000/api";

let lastPredictionData = null; // Store for report generation

function q(id) {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element: ${id}`);
  return el;
}

function setStatus(msg, type = "") {
  const el = q("status");
  el.textContent = msg;
  el.className = type ? `status ${type}` : "status";
}

function clearStatus() {
  q("status").textContent = "";
  q("status").className = "status";
}

function formatProb(p) {
  const pct = (parseFloat(p) * 100).toFixed(1);
  return `${pct}%`;
}

function getRiskLabel(prob) {
  const p = parseFloat(prob);
  if (p >= 0.75) return "CRITICAL";
  if (p >= 0.60) return "HIGH";
  if (p >= 0.40) return "MODERATE";
  return "LOW";
}

function generateDetailedReport(data) {
  const smiles = data.smiles || "";
  const tox21 = data.tox21_endpoints || {};
  const zinc = data.zinc_properties || {};
  const risk = data.risk_assessment || {};
  const alerts = data.structural_alerts || [];

  let report = "";
  report += "================================================================================\n";
  report += "                 UNIFIED TOXICITY & PROPERTY ASSESSMENT REPORT                  \n";
  report += "================================================================================\n\n";

  // INPUT MOLECULE
  report += "📝 INPUT MOLECULE\n";
  report += "--------------------------------------------------------------------------------\n";
  report += `SMILES: ${smiles}\n`;
  if (zinc.molecular_weight) report += `Molecular Weight: ${parseFloat(zinc.molecular_weight).toFixed(2)} g/mol\n`;
  if (zinc.logp) report += `logP (Descriptor): ${parseFloat(zinc.logp.value).toFixed(2)}\n`;
  report += "\n";

  // KEY INSIGHTS
  report += "🔎 Key structural insights\n";
  report += "--------------------------------------------------------------------------------\n";
  report += "- See per-endpoint predictions and properties below\n\n";

  // MOLECULAR PROPERTIES
  report += "📊 MOLECULAR PROPERTIES (ZINC250K)\n";
  report += "--------------------------------------------------------------------------------\n";
  if (zinc.logp) report += `logP      :   ${parseFloat(zinc.logp.value).toFixed(4)} ~ ${zinc.logp.category || "N/A"}   (Lipophilicity: ${parseFloat(zinc.logp.value).toFixed(2)})\n`;
  if (zinc.qed) report += `qed       :   ${parseFloat(zinc.qed.value).toFixed(4)} ~ ${zinc.qed.category || "N/A"}       (Drug-likeness: ${parseFloat(zinc.qed.value).toFixed(2)})\n`;
  if (zinc.sas) report += `SAS       :   ${parseFloat(zinc.sas.value).toFixed(4)} ~ ${zinc.sas.category || "N/A"}   (Complexity: ${parseFloat(zinc.sas.value).toFixed(2)})\n`;
  report += "\n";

  // TOXICITY ASSESSMENT
  report += "☢️  TOXICITY RISK ASSESSMENT (Tox21 - 12 Endpoints)\n";
  report += "--------------------------------------------------------------------------------\n";
  const endpoints = Object.entries(tox21)
    .sort(([, a], [, b]) => parseFloat(b.probability) - parseFloat(a.probability));
  
  endpoints.forEach(([name, data]) => {
    const prob = parseFloat(data.probability);
    const pct = (prob * 100).toFixed(2);
    const riskLabel = getRiskLabel(prob);
    let icon = "🔴";
    if (riskLabel === "HIGH") icon = "🟠";
    else if (riskLabel === "MODERATE") icon = "🟡";
    else if (riskLabel === "LOW") icon = "🟢";
    
    report += `${icon} ${name.padEnd(20)} : ${pct.padStart(6)}% ~ ${riskLabel.padEnd(10)}\n`;
  });
  report += "\n";

  // OVERALL ASSESSMENT
  report += "                              🎯 OVERALL ASSESSMENT                              \n";
  report += "================================================================================\n\n";
  report += `🔴 OVERALL RISK LEVEL: ${risk.overall_risk || "UNKNOWN"}\n`;
  if (risk.confidence) report += `   Confidence: ${(parseFloat(risk.confidence) * 100).toFixed(2)}%\n`;
  report += "\n";

  // RECOMMENDATIONS
  report += "💡 RECOMMENDATIONS\n";
  report += "--------------------------------------------------------------------------------\n";
  const recMap = {
    LOW: "✅ ACCEPTABLE - Likely safe for further development",
    MODERATE: "⚠️  CAUTION - Review high-risk endpoints; recommend further testing",
    HIGH: "❌ LIKELY UNSAFE - Multiple high-risk endpoints; reconsider compound",
    CRITICAL: "❌ DO NOT PROCEED - Unacceptable toxicity risk",
  };
  report += (recMap[risk.overall_risk] || "See endpoint predictions above") + "\n\n";

  // STRUCTURAL ALERTS
  if (alerts.length > 0) {
    report += "⚠️  STRUCTURAL ALERTS DETECTED\n";
    report += "--------------------------------------------------------------------------------\n";
    alerts.forEach(alert => {
      report += `• ${alert}\n`;
    });
    report += "\n";
  }

  // ADDITIONAL INFO
  report += "🔎 FINAL SUMMARY\n";
  report += "--------------------------------------------------------------------------------\n";
  report += "This compound assessment is based on ensemble machine learning models trained on\n";
  report += "the Tox21 dataset (12 assays) and ZINC molecular property prediction. Predictions\n";
  report += "combine XGBoost and LightGBM classifiers. For regulatory or clinical use, consult\n";
  report += "experimental validation and full toxicology reports.\n\n";

  report += "================================================================================\n";

  return report;
}

function openDetailedReport() {
  if (!lastPredictionData) {
    alert("No prediction data available");
    return;
  }

  const report = generateDetailedReport(lastPredictionData);
  
  // Format report for HTML display (preserve line breaks and monospace)
  const htmlReport = report
    .split("\n")
    .map((line) => {
      if (line.trim() === "") return "<p></p>";
      return `<p style="margin: 0; white-space: pre-wrap; font-family: monospace;">${escapeHtml(line)}</p>`;
    })
    .join("");

  q("reportContent").innerHTML = htmlReport;
  q("reportModal").style.display = "flex";
}

function closeDetailedReport() {
  q("reportModal").style.display = "none";
}

function downloadReport() {
  if (!lastPredictionData) {
    alert("No prediction data available");
    return;
  }

  const report = generateDetailedReport(lastPredictionData);
  
  // Create blob and download
  const blob = new Blob([report], { type: "text/plain" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `CodeCure_Report_${new Date().toISOString().split("T")[0]}.txt`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function escapeHtml(text) {
  const map = {
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#039;",
  };
  return text.replace(/[&<>"']/g, (m) => map[m]);
}

function renderEndpoints(endpoints) {
  const html = Object.entries(endpoints)
    .sort(([, a], [, b]) => parseFloat(b.probability) - parseFloat(a.probability))
    .map(([name, data]) => {
      const risk = getRiskLabel(data.probability);
      return `
      <div class="endpoint-card">
        <div class="endpoint-name">${name}</div>
        <div class="endpoint-prob">${formatProb(data.probability)}</div>
        <div class="endpoint-risk">${risk}</div>
      </div>
    `;
    })
    .join("");
  q("endpointsList").innerHTML = html;
}

function renderProperties(props) {
  const items = [
    ["logP", props.logp?.value, "Lipophilicity"],
    ["QED", props.qed?.value, "Drug-likeness"],
    ["SAS", props.sas?.value, "Synthesizability"],
  ];

  const html = items
    .map(([key, val, label]) => {
      if (val === null || val === undefined) return "";
      return `
      <div class="property-item">
        <div class="prop-label">${label}</div>
        <div class="prop-value mono">${parseFloat(val).toFixed(2)}</div>
      </div>
    `;
    })
    .join("");
  q("propertiesList").innerHTML = html;
}

function renderAlerts(alerts) {
  const section = q("alertsSection");
  const list = q("alertsList");
  if (!alerts || alerts.length === 0) {
    section.style.display = "none";
    return;
  }
  section.style.display = "block";
  list.innerHTML =
    "<p>" +
    alerts
      .map((alert) => `<span class="mono">${alert}</span>`)
      .join(" ") +
    "</p>";
}

function renderExplanations(explResult) {
  const section = q("explanationsSection");
  if (!explResult || typeof explResult !== "object" || Object.keys(explResult).length === 0) {
    section.style.display = "none";
    return;
  }
  section.style.display = "block";

  const tox21 = explResult.tox21 || {};
  const html = Object.entries(tox21)
    .slice(0, 6)
    .map(([endpt, info]) => {
      if (!info || info.error) return "";
      const top = (info.top || []).slice(0, 3);
      const features = top
        .map(
          (f) =>
            `<div><strong>${f.feature}</strong> (${f.direction} ${Math.abs(parseFloat(f.shap_contribution)).toFixed(3)})</div>`
        )
        .join("");
      return `
      <div class="explanation-item">
        <div class="explanation-endpoint">${endpt}</div>
        <div class="explanation-features">${features || "(no data)"}</div>
      </div>
    `;
    })
    .join("");
  q("explanationsList").innerHTML = html;
}

async function handleSubmit(e) {
  e.preventDefault();
  const smiles = (q("smilesInput").value || "").trim();
  const explain = q("explain-check").checked;

  if (!smiles) {
    setStatus("Please enter a SMILES string.", "error");
    return;
  }

  setStatus("Running prediction...", "loading");
  q("submitBtn").disabled = true;

  try {
    const body = { smiles, explain };
    const res = await fetch(`${API_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    if (!res.ok) {
      throw new Error(`API error: ${res.status}`);
    }

    const data = await res.json();
    if (data.error) {
      throw new Error(data.error);
    }

    // Store for report generation
    lastPredictionData = data;

    // Hide form, show results
    q("resultsContainer").style.display = "block";
    clearStatus();

    // Risk assessment
    const overallEl = q("overallRisk");
    overallEl.textContent = data.risk_assessment.overall_risk;
    overallEl.className = `risk-label ${data.risk_assessment.overall_risk.toLowerCase()}`;

    const explanation = {
      LOW: "This compound shows a favorable predicted safety profile.",
      MODERATE: "This compound shows moderate predicted toxicity risk; further evaluation recommended.",
      HIGH: "This compound shows elevated predicted toxicity risk.",
      CRITICAL: "This compound shows critical predicted toxicity across multiple assays.",
    };
    q("riskExplanation").textContent =
      explanation[data.risk_assessment.overall_risk] || "See endpoint probabilities below.";

    // Endpoints
    renderEndpoints(data.tox21_endpoints);

    // Properties
    renderProperties(data.zinc_properties);

    // Alerts
    renderAlerts(data.structural_alerts);

    // Explanations (if requested)
    if (explain) {
      renderExplanations(data.explanations);
    } else {
      q("explanationsSection").style.display = "none";
    }

    setStatus(`✓ Prediction complete (confidence: ${(data.risk_assessment.confidence * 100).toFixed(0)}%)`, "success");
  } catch (err) {
    setStatus(`Error: ${err.message || "unknown error"}`, "error");
    q("resultsContainer").style.display = "none";
  } finally {
    q("submitBtn").disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  q("predictForm").addEventListener("submit", handleSubmit);
  q("viewReportBtn").addEventListener("click", openDetailedReport);
  q("downloadReportBtn").addEventListener("click", downloadReport);
  q("closeModalBtn").addEventListener("click", closeDetailedReport);
  
  // Close modal on background click
  q("reportModal").addEventListener("click", (e) => {
    if (e.target === q("reportModal")) {
      closeDetailedReport();
    }
  });
});
