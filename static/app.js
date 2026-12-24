const features = ["cpu_r","load_1","load_5","mem_u","disk_q","disk_r","disk_w","disk_u","eth1_fi","eth1_fo","tcp_timeouts"];

document.querySelectorAll(".tab").forEach(tab => tab.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach(item => item.classList.remove("active"));
  tab.classList.add("active");
  document.querySelector("#csvPanel").classList.toggle("hidden", tab.dataset.tab !== "csv");
  document.querySelector("#pastePanel").classList.toggle("hidden", tab.dataset.tab !== "paste");
}));

document.querySelector("#featureList").textContent = features.map((item,index) => `${index+1}. ${item}`).join("  ·  ");
document.querySelector("#fileInput").addEventListener("change", event => {
  document.querySelector("#fileName").textContent = event.target.files[0]?.name || "No file selected";
});

function status(message, isError=false) {
  const element = document.querySelector("#status");
  element.textContent = message;
  element.className = `status${isError ? " error" : ""}`;
  element.classList.remove("hidden");
}

function renderResults(payload) {
  const results = payload.results || [];
  if (!results.length) {
    document.querySelector("#results").innerHTML = "";
    return;
  }
  const first = results[0];
  document.querySelector("#results").innerHTML = `
    <div class="result-card">
      <div class="metric"><span>Status</span><strong><span class="badge ${first.is_anomaly ? "anomaly" : "normal"}">${first.prediction}</span></strong></div>
      <div class="metric"><span>MSE</span><strong>${first.mse.toExponential(6)}</strong></div>
      <div class="metric"><span>Threshold</span><strong>${Number(first.threshold).toExponential(6)}</strong></div>
    </div>
    ${results.length > 1 ? `<table class="result-table"><thead><tr><th>Sequence</th><th>Rows</th><th>MSE</th><th>Status</th></tr></thead><tbody>${results.map((item,index)=>`<tr><td>${index+1}</td><td>${item.start_row}-${item.end_row}</td><td>${item.mse.toExponential(6)}</td><td><span class="badge ${item.is_anomaly?"anomaly":"normal"}">${item.prediction}</span></td></tr>`).join("")}</tbody></table>` : ""}
  `;
}

async function parseJsonResponse(response) {
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "Request failed");
  return body;
}

document.querySelector("#uploadButton").addEventListener("click", async () => {
  const file = document.querySelector("#fileInput").files[0];
  if (!file) return status("Choose a CSV file first.", true);
  const form = new FormData();
  form.append("file", file);
  form.append("step", document.querySelector("#stepInput").value);
  form.append("threshold", document.querySelector("#uploadThreshold").value);
  status("Loading model and running prediction...");
  try {
    const response = await fetch("/api/predict-upload", {method:"POST", body:form});
    const payload = await parseJsonResponse(response);
    renderResults(payload);
    status(`Prediction complete: ${payload.sequence_count} sequence(s).${payload.truncated ? " Results limited to 500 sequences." : ""}`);
  } catch (error) { status(error.message, true); }
});

document.querySelector("#sampleButton").addEventListener("click", async () => {
  try {
    const response = await fetch("/api/sample");
    const payload = await parseJsonResponse(response);
    document.querySelector("#sequenceInput").value = payload.sequence.map(row => row.join(",")).join("\n");
  } catch (error) { status(error.message, true); }
});

document.querySelector("#randomTextButton").addEventListener("click", async () => {
  try {
    const response = await fetch("/api/random-text");
    const payload = await parseJsonResponse(response);
    document.querySelector("#sequenceInput").value = payload.sequence.map(row => row.join(",")).join("\n");
  } catch (error) { status(error.message, true); }
});

document.querySelector("#pasteButton").addEventListener("click", async () => {
  const lines = document.querySelector("#sequenceInput").value.trim().split(/\n+/).filter(Boolean);
  if (lines.length !== 40) return status(`Expected 40 rows, received ${lines.length}.`, true);
  const sequence = lines.map((line,index) => {
    const values = line.trim().split(/[\s,]+/).filter(Boolean).map(Number);
    if (values.length !== 11 || values.some(Number.isNaN)) throw new Error(`Row ${index+1} must contain 11 numeric values.`);
    return values;
  });
  status("Loading model and running prediction...");
  try {
    const response = await fetch("/api/predict", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({sequence, threshold:Number(document.querySelector("#pasteThreshold").value)})
    });
    const payload = await parseJsonResponse(response);
    renderResults(payload);
    status("Prediction complete.");
  } catch (error) { status(error.message, true); }
});
