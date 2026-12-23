
import { useEffect, useMemo, useState } from "react";
import BladeViewer from "./components/BladeViewer";
import TemperatureHeatmap from "./components/TemperatureHeatmap";
import { loadPredictions } from "./services/predictionService";

export default function App() {
  const [data, setData] = useState(null);
  const [frameIndex, setFrameIndex] = useState(0);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;

    loadPredictions()
      .then((result) => {
        if (active) {
          setData(result);
          setFrameIndex(0);
        }
      })
      .catch((err) => {
        if (active) setError(err.message || "Failed to load predictions.");
      });

    return () => {
      active = false;
    };
  }, []);

  const frameKeys = data?.frameKeys ?? [];
  const safeFrameIndex = Math.min(
    frameIndex,
    Math.max(0, frameKeys.length - 1)
  );
  const currentTime = frameKeys[safeFrameIndex];

  const temperatures = useMemo(() => {
    if (!data || currentTime === undefined) return [];

    return data.temperatureFrames?.[currentTime] ?? [];
  }, [data, currentTime]);

  const stats = useMemo(() => {
    if (!temperatures.length) return null;

    const min = Math.min(...temperatures);
    const max = Math.max(...temperatures);
    const mean =
      temperatures.reduce((sum, value) => sum + value, 0) /
      temperatures.length;

    return { min, max, mean };
  }, [temperatures]);

  if (error) {
    return (
      <main className="status-screen">
        <h1>Aero-Twin</h1>
        <p className="error-message">{error}</p>
        <p>
          Check that deepxde_blade_predictions.json exists inside
          frontend/public/.
        </p>
      </main>
    );
  }

  if (!data) {
    return (
      <main className="status-screen">
        <h1>Aero-Twin</h1>
        <p>Loading DeepXDE temperature predictions...</p>
      </main>
    );
  }

  if (!stats || !frameKeys.length) {
    return (
      <main className="status-screen">
        <h1>Aero-Twin</h1>
        <p>No valid temperature frames found in the prediction data.</p>
      </main>
    );
  }

  return (
    <main className="dashboard">
      <header className="dashboard-header">
        <div>
          <p className="eyebrow">THERMAL DIGITAL TWIN</p>
          <h1>Aero-Twin</h1>
          <p>3D Turbine Blade Temperature Visualization</p>
        </div>

        <span className="model-status">DeepXDE · PyTorch</span>
      </header>

      <section className="stats-grid">
        <article className="stat-card">
          <span>Minimum temperature</span>
          <strong>{stats.min.toFixed(2)} K</strong>
        </article>

        <article className="stat-card">
          <span>Average temperature</span>
          <strong>{stats.mean.toFixed(2)} K</strong>
        </article>

        <article className="stat-card">
          <span>Maximum temperature</span>
          <strong>{stats.max.toFixed(2)} K</strong>
        </article>

        <article className="stat-card">
          <span>Blade surface points</span>
          <strong>{data.vertices.length.toLocaleString()}</strong>
        </article>
      </section>

      <section className="visualization-grid">
        <article className="panel">
          <div className="panel-heading">
            <h2>3D Blade Temperature</h2>
            <span>Drag to rotate · Scroll to zoom</span>
          </div>

          <BladeViewer
            vertices={data.vertices}
            temperatures={temperatures}
          />
        </article>

        <article className="panel">
          <div className="panel-heading">
            <h2>Temperature Heatmap</h2>
            <span>Surface point distribution</span>
          </div>

          <TemperatureHeatmap temperatures={temperatures} />
        </article>
      </section>

      <section className="panel timeline-panel">
        <div className="timeline-heading">
          <h2>Simulation Timeline</h2>
          <strong>{Number(currentTime).toFixed(1)} seconds</strong>
        </div>

        <input
          className="timeline-slider"
          type="range"
          min="0"
          max={frameKeys.length - 1}
          step="1"
          value={safeFrameIndex}
          onChange={(event) =>
            setFrameIndex(Number(event.target.value))
          }
        />

        <div className="timeline-labels">
          <span>{frameKeys[0]} s</span>
          <span>{frameKeys[frameKeys.length - 1]} s</span>
        </div>
      </section>

      <footer className="dashboard-footer">
        <p>
          Model: {data.metadata?.model ?? "DeepXDE thermal PINN"}
        </p>
        <p>
          Illustrative bounding-box surrogate; not a CAD-conformal blade
          volume solution.
        </p>
      </footer>
    </main>
  );
}
