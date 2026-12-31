import React from "react";

export default function InverseTelemetry({
  historyData,
  apiOnline,
  discoveredAlpha,
  currentTime,
  sensorCount,
}) {
  const width = 300;
  const height = 90;
  const pad = 18;

  const history = historyData?.history || [];
  const meta = historyData?.metadata || {};

  // Build SVG polyline for discovered alpha over epochs
  const alphas = history.map((h) => h.alpha_est);
  const alphaMin = alphas.length ? Math.min(...alphas) * 0.9 : 0;
  const alphaMax = alphas.length ? Math.max(...alphas) * 1.1 : 0.03;
  const alphaSpan = Math.max(alphaMax - alphaMin, 1e-6);
  const maxEpoch = history.length ? history[history.length - 1].epoch : 1500;

  const alphaPoints = history
    .map((pt) => {
      const x = pad + (pt.epoch / maxEpoch) * (width - 2 * pad);
      const yNorm = (pt.alpha_est - alphaMin) / alphaSpan;
      const y = height - pad - yNorm * (height - 2 * pad);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  // Build SVG polyline for total loss (log scale for clean decay visual)
  const logLosses = history.map((h) => Math.log10(Math.max(h.loss_total, 1e-8)));
  const lossMin = logLosses.length ? Math.min(...logLosses) : -4;
  const lossMax = logLosses.length ? Math.max(...logLosses) : 0;
  const lossSpan = Math.max(lossMax - lossMin, 1e-4);

  const lossPoints = history
    .map((pt, idx) => {
      const x = pad + (pt.epoch / maxEpoch) * (width - 2 * pad);
      const yNorm = (logLosses[idx] - lossMin) / lossSpan;
      const y = height - pad - yNorm * (height - 2 * pad);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  // Dashed reference line if present in metadata
  let refY = null;
  if (meta.alpha_reference !== undefined && history.length) {
    const refNorm = (meta.alpha_reference - alphaMin) / alphaSpan;
    if (refNorm >= 0 && refNorm <= 1) {
      refY = height - pad - refNorm * (height - 2 * pad);
    }
  }

  return (
    <div
      style={{
        background: "rgba(15, 23, 42, 0.88)",
        border: "1px solid rgba(148, 163, 184, 0.28)",
        borderRadius: "10px",
        padding: "12px 14px",
        color: "#e2e8f0",
        fontFamily: "monospace",
        fontSize: "11px",
        width: "328px",
        boxShadow: "0 8px 24px rgba(0, 0, 0, 0.35)",
      }}
    >
      {/* Header */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: "8px",
        }}
      >
        <span style={{ fontWeight: "bold", color: "#38bdf8", fontSize: "12px" }}>
          Week 3 Inverse PINN Audit
        </span>
        <span style={{ color: apiOnline ? "#4ade80" : "#fbbf24" }}>
          ● {apiOnline ? "ROCm Live API" : "Offline"}
        </span>
      </div>

      {/* Key KPIs */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "1fr 1fr 1fr",
          gap: "6px",
          marginBottom: "10px",
        }}
      >
        <div style={{ background: "#0f172a", padding: "6px", borderRadius: "6px" }}>
          <div style={{ color: "#94a3b8", fontSize: "10px" }}>α Discovered</div>
          <div style={{ color: "#f97316", fontWeight: "bold" }}>
            {discoveredAlpha ? discoveredAlpha.toFixed(6) : "—"}
          </div>
        </div>
        <div style={{ background: "#0f172a", padding: "6px", borderRadius: "6px" }}>
          <div style={{ color: "#94a3b8", fontSize: "10px" }}>Sensors</div>
          <div style={{ color: "#22d3ee", fontWeight: "bold" }}>{sensorCount} TC</div>
        </div>
        <div style={{ background: "#0f172a", padding: "6px", borderRadius: "6px" }}>
          <div style={{ color: "#94a3b8", fontSize: "10px" }}>Playback t</div>
          <div style={{ color: "#a78bfa", fontWeight: "bold" }}>
            {currentTime.toFixed(1)} s
          </div>
        </div>
      </div>

      {/* Alpha Convergence Chart */}
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "3px" }}>
        <span>Thermal Diffusivity α (m²/s)</span>
        <span style={{ color: "#f97316" }}>
          {history.length ? `${maxEpoch} epochs` : "No data"}
        </span>
      </div>
      <svg
        width={width}
        height={height}
        style={{ background: "#0f172a", borderRadius: "6px", display: "block" }}
      >
        {refY !== null && (
          <line
            x1={pad}
            y1={refY}
            x2={width - pad}
            y2={refY}
            stroke="#4ade80"
            strokeDasharray="4,3"
            strokeWidth="1"
          />
        )}
        {alphaPoints && (
          <polyline fill="none" stroke="#f97316" strokeWidth="2" points={alphaPoints} />
        )}
        <text x={pad} y={height - 4} fill="#64748b" fontSize="9">
          0
        </text>
        <text x={width - pad - 24} y={height - 4} fill="#64748b" fontSize="9">
          {maxEpoch}
        </text>
      </svg>

      {/* Loss Convergence Chart */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          marginTop: "8px",
          marginBottom: "3px",
        }}
      >
        <span>Total Loss (log₁₀ scale)</span>
        <span style={{ color: "#38bdf8" }}>
          {history.length ? history[history.length - 1].loss_total.toExponential(2) : "—"}
        </span>
      </div>
      <svg
        width={width}
        height={height}
        style={{ background: "#0f172a", borderRadius: "6px", display: "block" }}
      >
        {lossPoints && (
          <polyline fill="none" stroke="#38bdf8" strokeWidth="2" points={lossPoints} />
        )}
        <text x={pad} y={height - 4} fill="#64748b" fontSize="9">
          Epoch 1
        </text>
        <text x={width - pad - 24} y={height - 4} fill="#64748b" fontSize="9">
          {maxEpoch}
        </text>
      </svg>
    </div>
  );
}
