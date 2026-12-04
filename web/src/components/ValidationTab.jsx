import React, { useEffect, useState } from "react";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

function fmt(v, digits = 4) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return typeof v === "number" ? v.toFixed(digits) : String(v);
}

export default function ValidationTab() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(`${API_BASE}/validation`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((d) => {
        setData(d);
        setError("");
      })
      .catch((err) => setError(`Could not load validation metrics: ${err.message}`));
  }, []);

  if (error) {
    return (
      <div className="validation-page">
        <div className="error-banner">{error}</div>
      </div>
    );
  }
  if (!data) {
    return <div className="validation-page">Loading validation metrics...</div>;
  }

  return (
    <div className="validation-page">
      <div className="val-header">
        <h2>Model Validation, OOD Gate & Ablation Study</h2>
        <span className="badge supported">
          Recommender Accuracy: {(data.recommender_accuracy * 100).toFixed(1)}% ({data.recommender_count} scenarios)
        </span>
      </div>

      <section className="val-section">
        <h3>1. CV vs Stress-Split Model Comparison</h3>
        <table className="val-table">
          <thead>
            <tr>
              <th>Split</th>
              <th>Model</th>
              <th>MAE</th>
              <th>RMSE</th>
              <th>R²</th>
              <th>MAE A</th>
              <th>MAE B</th>
              <th>MAE C</th>
              <th>MAE D</th>
              <th>MAE E</th>
            </tr>
          </thead>
          <tbody>
            {data.metrics_summary.map((r, i) => (
              <tr key={i}>
                <td>{r.split}</td>
                <td>{r.model}</td>
                <td>{fmt(r.mae)}</td>
                <td>{fmt(r.rmse)}</td>
                <td>{fmt(r.r2)}</td>
                <td>{fmt(r.mae_class_A)}</td>
                <td>{fmt(r.mae_class_B)}</td>
                <td>{fmt(r.mae_class_C)}</td>
                <td>{fmt(r.mae_class_D)}</td>
                <td>{fmt(r.mae_class_E)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="val-section">
        <h3>2. Conformal Coverage, Width & OOD Gate (CV vs Stress)</h3>
        <table className="val-table">
          <thead>
            <tr>
              <th>Split</th>
              <th>Windows</th>
              <th>Scenarios</th>
              <th>Hybrid MAE</th>
              <th>Ensemble MAE</th>
              <th>90% Coverage</th>
              <th>Mean Width</th>
              <th>Unsupported Rate</th>
              <th>MAE (Supported)</th>
              <th>MAE (Unsupported)</th>
            </tr>
          </thead>
          <tbody>
            {data.phase6_summary.map((r, i) => (
              <tr key={i}>
                <td>{r.split}</td>
                <td>{r.n_rows}</td>
                <td>{r.n_scenarios}</td>
                <td>{fmt(r.hybrid_mae)}</td>
                <td>{fmt(r.ensemble_mae)}</td>
                <td>{(r.coverage_90 * 100).toFixed(1)}%</td>
                <td>{fmt(r.mean_width_90, 3)}</td>
                <td>{(r.unsupported_rate * 100).toFixed(1)}%</td>
                <td>{fmt(r.mae_supported, 3)}</td>
                <td>{fmt(r.mae_unsupported, 3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="val-section">
        <h3>3. Ablation Study</h3>
        <table className="val-table">
          <thead>
            <tr>
              <th>Variant</th>
              <th>CV MAE</th>
              <th>CV R²</th>
              <th>CV 90% Cov</th>
              <th>Stress MAE</th>
              <th>Stress R²</th>
              <th>Stress 90% Cov</th>
            </tr>
          </thead>
          <tbody>
            {data.ablation_summary.map((r, i) => (
              <tr key={i}>
                <td>{r.variant}</td>
                <td>{fmt(r.cv_mae)}</td>
                <td>{fmt(r.cv_r2)}</td>
                <td>{r.cv_coverage_90 != null ? `${(r.cv_coverage_90 * 100).toFixed(1)}%` : "N/A"}</td>
                <td>{fmt(r.stress_mae)}</td>
                <td>{fmt(r.stress_r2)}</td>
                <td>{r.stress_coverage_90 != null ? `${(r.stress_coverage_90 * 100).toFixed(1)}%` : "N/A"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
