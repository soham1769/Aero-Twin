import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import InverseTelemetry from "./components/InverseTelemetry";

function scalarToColor(val, minVal, maxVal, palette = "thermal") {
  const range = maxVal - minVal || 1;
  const t = Math.max(0, Math.min(1, (val - minVal) / range));
  const color = new THREE.Color();

  if (palette === "velocity") {
    color.setHSL(0.72 - t * 0.54, 0.95, 0.48);
  } else {
    color.setHSL((1 - t) * 0.66, 1, 0.5);
  }

  return color;
}

export default function App() {
  const mountRef = useRef(null);
  const sceneRef = useRef(null);
  const meshRef = useRef(null);

  const [showSensors, setShowSensors] = useState(true);
  const [sensors, setSensors] = useState([]);
  const [inverseHistory, setInverseHistory] = useState(null);
  const [apiOnline, setApiOnline] = useState(false);
  const [discoveredAlpha, setDiscoveredAlpha] = useState(null);

  const [bladeData, setBladeData] = useState(null);
  const [dataSource, setDataSource] = useState("Loading...");
  const [loadError, setLoadError] = useState("");
  const [frameIndex, setFrameIndex] = useState(0);
  const [isPlaying, setIsPlaying] = useState(true);
  const [viewMode, setViewMode] = useState("surface");
  const [fieldMode, setFieldMode] = useState("temperature");
  const [probeInfo, setProbeInfo] = useState(null);

  // Load Week 3 backend telemetry & mock thermocouple sensors
  useEffect(() => {
    const loadWeek3Data = async () => {
      try {
        const healthRes = await fetch("http://127.0.0.1:8000/api/health");
        if (healthRes.ok) {
          const health = await healthRes.json();
          setApiOnline(true);
          setDiscoveredAlpha(health.discovered_alpha);
        }
        const histRes = await fetch("http://127.0.0.1:8000/api/week3/inverse-history");
        if (histRes.ok) {
          setInverseHistory(await histRes.json());
        }
      } catch {
        setApiOnline(false);
      }

      try {
        const sRes = await fetch("http://127.0.0.1:8000/api/week3/sensors");
        if (sRes.ok) {
          const sData = await sRes.json();
          setSensors(sData.sensors || []);
          return;
        }
      } catch {
        // Fall through to local public JSON
      }

      try {
        const fallbackRes = await fetch("/mock_sensors_week3.json");
        if (fallbackRes.ok) {
          const sData = await fallbackRes.json();
          setSensors(sData.sensors || []);
        }
      } catch (err) {
        console.warn("Could not load mock sensors:", err);
      }
    };

    loadWeek3Data();
  }, []);

  // Load Week 2 dataset, with Week 1 fallback
  useEffect(() => {
    let cancelled = false;

    async function loadDataset() {
      try {
        let data = null;
        let source = "";

        try {
          const response = await fetch("/blade_week2_predictions.json");

          if (response.ok) {
            data = await response.json();
            source = "Week 2 Coupled Navier-Stokes + Heat PINN";
          }
        } catch {
          // Continue with Week 1 fallback
        }

        if (!data) {
          const response = await fetch("/blade_week1_predictions.json");

          if (!response.ok) {
            throw new Error(`Week 1 dataset request failed (${response.status})`);
          }

          data = await response.json();
          source = "Week 1 Thermal PINN + Boundary Layer Preview";

          // Generate preview airflow if velocity data is unavailable
          if (!data.velocity_frames_ms) {
            const velocityFrames = {};
            const times = data?.metadata?.timesteps_sec ?? [];

            times.forEach((time) => {
              const key = Number(time).toFixed(1);

              velocityFrames[key] = data.vertices.map((vertex) => {
                const chordNorm = Math.max(0, Math.min(1, (vertex[0] + 1) / 2));
                const spanFactor = 0.85 + 0.15 * ((vertex[2] + 1) / 2);
                const velocity =
                  (18 + 95 * Math.sin(chordNorm * Math.PI * 0.85)) * spanFactor;

                return Number(velocity.toFixed(2));
              });
            });

            data.metadata.vel_min_ms = 0;
            data.metadata.vel_max_ms = 120;
            data.velocity_frames_ms = velocityFrames;
          }
        }

        if (!data?.vertices?.length || !data?.metadata?.timesteps_sec?.length) {
          throw new Error("Dataset is missing vertices or timesteps.");
        }

        if (!data.temperature_frames_K) {
          throw new Error("Dataset is missing temperature_frames_K.");
        }

        if (!cancelled) {
          setBladeData(data);
          setDataSource(source);
          setFrameIndex(data.metadata.timesteps_sec.length - 1);
          setLoadError("");
        }
      } catch (error) {
        console.error("Failed to load PINN dataset:", error);

        if (!cancelled) {
          setLoadError(error.message || "Unable to load dataset.");
          setDataSource("Dataset unavailable");
        }
      }
    }

    loadDataset();

    return () => {
      cancelled = true;
    };
  }, []);

  // Timeline animation
  useEffect(() => {
    if (!isPlaying || !bladeData) return;

    const totalFrames = bladeData.metadata.timesteps_sec.length;
    if (totalFrames <= 1) return;

    const interval = window.setInterval(() => {
      setFrameIndex((previous) => (previous + 1) % totalFrames);
    }, 220);

    return () => window.clearInterval(interval);
  }, [isPlaying, bladeData]);

  // Initialize Three.js scene
  useEffect(() => {
    if (!bladeData || !mountRef.current) return;

    const container = mountRef.current;
    const width = Math.max(container.clientWidth, 1);
    const height = Math.max(container.clientHeight, 1);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0f19);
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
    camera.position.set(1.9, 1.35, 2.3);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    // Lighting
    scene.add(new THREE.AmbientLight(0xffffff, 0.65));

    const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.9);
    dirLight1.position.set(3, 5, 4);
    scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0x93c5fd, 0.4);
    dirLight2.position.set(-3, -2, -4);
    scene.add(dirLight2);

    // Grid and axes
    const grid = new THREE.GridHelper(4, 20, 0x334155, 0x1e293b);
    grid.position.y = -0.5;
    scene.add(grid);

    scene.add(new THREE.AxesHelper(1.1));

    // Airflow arrows
    [-0.65, -0.22, 0.22, 0.65].forEach((zOffset) => {
      const arrow = new THREE.ArrowHelper(
        new THREE.Vector3(1, 0, 0),
        new THREE.Vector3(-1.75, 0, zOffset),
        0.55,
        0x38bdf8,
        0.14,
        0.09
      );
      scene.add(arrow);
    });

    const { vertices, metadata } = bladeData;
    const nSpan = metadata.n_span || 40;
    const nChord = metadata.n_chord || 50;

    const positions = new Float32Array(vertices.length * 3);
    const colors = new Float32Array(vertices.length * 3);

    vertices.forEach((vertex, index) => {
      positions[index * 3] = vertex[0];
      positions[index * 3 + 1] = vertex[1];
      positions[index * 3 + 2] = vertex[2];
    });

    // Generate mesh indices
    const indices = [];

    for (let span = 0; span < nSpan - 1; span++) {
      for (let side = 0; side < 2; side++) {
        for (let chord = 0; chord < nChord - 1; chord++) {
          const row1 = span * (2 * nChord) + side * nChord + chord;
          const row2 = (span + 1) * (2 * nChord) + side * nChord + chord;

          if (row1 + 1 < vertices.length && row2 + 1 < vertices.length) {
            indices.push(row1, row2, row1 + 1);
            indices.push(row1 + 1, row2, row2 + 1);
          }
        }
      }
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();

    const surfaceMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.35,
      metalness: 0.25,
      side: THREE.DoubleSide,
    });

    const bladeMesh = new THREE.Mesh(geometry, surfaceMat);
    scene.add(bladeMesh);

    // Point visualization
    const pointsMat = new THREE.PointsMaterial({
      size: 0.04,
      vertexColors: true,
    });

    const bladePoints = new THREE.Points(geometry, pointsMat);
    bladePoints.visible = false;
    scene.add(bladePoints);

    meshRef.current = {
      geometry,
      surfaceMat,
      bladeMesh,
      bladePoints,
      currentTemps: null,
      currentVels: null,
    };

    // Virtual thermal-fluid probe
    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();

    const onMouseMove = (event) => {
      const rect = renderer.domElement.getBoundingClientRect();
      mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

      raycaster.setFromCamera(mouse, camera);
      const hits = raycaster.intersectObject(bladeMesh);

      if (hits.length > 0 && hits[0].face) {
        const hit = hits[0];
        const vertexIndex = hit.face.a;
        const current = meshRef.current;

        if (current?.currentTemps?.[vertexIndex] != null) {
          setProbeInfo({
            x: hit.point.x.toFixed(2),
            y: hit.point.y.toFixed(2),
            z: hit.point.z.toFixed(2),
            tempK: current.currentTemps[vertexIndex],
            velMs: current.currentVels?.[vertexIndex] ?? 0,
          });
        }
      } else {
        setProbeInfo(null);
      }
    };

    renderer.domElement.addEventListener("mousemove", onMouseMove);

    // Animation loop
    let animationId;
    const animate = () => {
      animationId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    // Responsive resizing
    const handleResize = () => {
      const newWidth = Math.max(container.clientWidth, 1);
      const newHeight = Math.max(container.clientHeight, 1);
      camera.aspect = newWidth / newHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(newWidth, newHeight);
    };

    window.addEventListener("resize", handleResize);

    // Cleanup
    return () => {
      cancelAnimationFrame(animationId);
      window.removeEventListener("resize", handleResize);
      renderer.domElement.removeEventListener("mousemove", onMouseMove);

      controls.dispose();
      geometry.dispose();
      surfaceMat.dispose();
      pointsMat.dispose();
      renderer.dispose();

      if (container.contains(renderer.domElement)) {
        container.removeChild(renderer.domElement);
      }

      sceneRef.current = null;
      meshRef.current = null;
    };
  }, [bladeData]);

  // Render 25 virtual thermocouple sensor pins on the blade
  useEffect(() => {
    if (!sceneRef.current) return;

    const existing = sceneRef.current.getObjectByName("week3_thermocouples");
    if (existing) {
      existing.traverse((child) => {
        if (child.isMesh) {
          child.geometry?.dispose();
          child.material?.dispose();
        }
      });
      sceneRef.current.remove(existing);
    }

    if (!showSensors || sensors.length === 0) return;

    const group = new THREE.Group();
    group.name = "week3_thermocouples";

    const pinGeo = new THREE.SphereGeometry(0.018, 12, 12);
    const pinMat = new THREE.MeshStandardMaterial({
      color: 0x22d3ee,
      emissive: 0x06b6d4,
      emissiveIntensity: 0.75,
      roughness: 0.25,
    });

    sensors.forEach((s) => {
      const [x, y, z] = s.coords;
      const mesh = new THREE.Mesh(pinGeo, pinMat);
      mesh.position.set(x, y, z);
      mesh.userData = { sensorId: s.sensor_id };
      group.add(mesh);
    });

    sceneRef.current.add(group);
  }, [bladeData, sensors, showSensors]);

  // Update temperature and velocity colors
  useEffect(() => {
    if (!bladeData || !meshRef.current) return;

    const { geometry, surfaceMat, bladeMesh, bladePoints } = meshRef.current;
    const time = bladeData.metadata.timesteps_sec[frameIndex];
    if (time == null) return;

    const timeKey = Number(time).toFixed(1);
    const temps = bladeData.temperature_frames_K?.[timeKey];
    const vels = bladeData.velocity_frames_ms?.[timeKey];
    if (!temps) return;

    meshRef.current.currentTemps = temps;
    meshRef.current.currentVels = vels || null;

    const useVelocity = fieldMode === "velocity" && Array.isArray(vels);
    const activeValues = useVelocity ? vels : temps;

    const minVal = useVelocity
      ? (bladeData.metadata.vel_min_ms ?? 0)
      : (bladeData.metadata.temp_min_K ?? Math.min(...temps));

    const maxVal = useVelocity
      ? (bladeData.metadata.vel_max_ms ?? 120)
      : (bladeData.metadata.temp_max_K ?? Math.max(...temps));

    const palette = useVelocity ? "velocity" : "thermal";
    const colorAttribute = geometry.getAttribute("color");
    const count = Math.min(activeValues.length, colorAttribute.count);

    for (let index = 0; index < count; index++) {
      const color = scalarToColor(activeValues[index], minVal, maxVal, palette);
      colorAttribute.setXYZ(index, color.r, color.g, color.b);
    }

    colorAttribute.needsUpdate = true;

    bladeMesh.visible = viewMode !== "points";
    surfaceMat.wireframe = viewMode === "wireframe";
    bladePoints.visible = viewMode === "points";
  }, [bladeData, frameIndex, viewMode, fieldMode]);

  // Timeline values
  const timesteps = bladeData?.metadata?.timesteps_sec ?? [];
  const currentTime = timesteps[frameIndex] != null ? Number(timesteps[frameIndex]) : 0;
  const currentTimeStr = currentTime.toFixed(1);
  const isVelocityView = fieldMode === "velocity";

  return (
    <div
      style={{
        width: "100vw",
        height: "100vh",
        display: "flex",
        flexDirection: "column",
        overflow: "hidden",
        background: "#0b0f19",
        color: "#f8fafc",
        fontFamily: "sans-serif",
      }}
    >
      {/* Header */}
      <header
        style={{
          padding: "12px 24px",
          borderBottom: "1px solid #1e293b",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "12px",
        }}
      >
        <div>
          <h2 style={{ margin: 0, fontSize: "1.1rem" }}>
            AeroTwin — Coupled Thermo-Fluid 3D Digital Twin
          </h2>

          <span style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
            {dataSource} •{" "}
            {bladeData
              ? `${bladeData.metadata.num_vertices ?? bladeData.vertices.length} Nodes`
              : "Loading..."}
          </span>

          {loadError && (
            <div style={{ color: "#fca5a5", fontSize: "0.8rem", marginTop: 4 }}>
              {loadError}
            </div>
          )}
        </div>

        {/* Controls */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "12px",
            flexWrap: "wrap",
          }}
        >
          {/* Temperature / Velocity */}
          <div
            style={{
              display: "flex",
              background: "#1e293b",
              borderRadius: "6px",
              padding: "2px",
              border: "1px solid #334155",
            }}
          >
            {[
              { id: "temperature", label: "Temp (K)" },
              { id: "velocity", label: "Velocity (m/s)" },
            ].map((field) => (
              <button
                key={field.id}
                onClick={() => setFieldMode(field.id)}
                style={{
                  padding: "5px 10px",
                  borderRadius: "4px",
                  border: "none",
                  cursor: "pointer",
                  fontSize: "0.8rem",
                  fontWeight: "bold",
                  background: fieldMode === field.id ? "#0ea5e9" : "transparent",
                  color: fieldMode === field.id ? "#fff" : "#94a3b8",
                }}
              >
                {field.label}
              </button>
            ))}
          </div>

          {/* View modes */}
          <div
            style={{
              display: "flex",
              background: "#1e293b",
              borderRadius: "6px",
              padding: "2px",
              border: "1px solid #334155",
            }}
          >
            {["surface", "wireframe", "points"].map((mode) => (
              <button
                key={mode}
                onClick={() => setViewMode(mode)}
                style={{
                  padding: "5px 10px",
                  borderRadius: "4px",
                  border: "none",
                  cursor: "pointer",
                  fontSize: "0.8rem",
                  textTransform: "capitalize",
                  background: viewMode === mode ? "#3b82f6" : "transparent",
                  color: viewMode === mode ? "#fff" : "#94a3b8",
                }}
              >
                {mode}
              </button>
            ))}
          </div>

          {/* Sensor toggle */}
          <button
            onClick={() => setShowSensors((v) => !v)}
            style={{
              padding: "6px 12px",
              borderRadius: "6px",
              border: "1px solid rgba(148, 163, 184, 0.25)",
              cursor: "pointer",
              fontSize: "0.8rem",
              fontWeight: "bold",
              background: showSensors ? "#06b6d4" : "#1e293b",
              color: showSensors ? "#fff" : "#94a3b8",
            }}
          >
            {showSensors
              ? `Hide Sensors (${sensors.length})`
              : `Show Sensors (${sensors.length})`}
          </button>

          {/* Play / Pause */}
          <button
            onClick={() => setIsPlaying((playing) => !playing)}
            disabled={!bladeData || timesteps.length <= 1}
            style={{
              padding: "6px 14px",
              borderRadius: "6px",
              border: "none",
              cursor: "pointer",
              fontWeight: "bold",
              background: isPlaying ? "#ef4444" : "#10b981",
              color: "#fff",
            }}
          >
            {isPlaying ? "Pause" : "Play"}
          </button>

          {/* Timeline slider */}
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <input
              type="range"
              min="0"
              max={Math.max(0, timesteps.length - 1)}
              value={Math.min(frameIndex, Math.max(0, timesteps.length - 1))}
              disabled={!bladeData}
              onChange={(event) => {
                setIsPlaying(false);
                setFrameIndex(Number(event.target.value));
              }}
              style={{ width: "120px", cursor: "pointer" }}
            />

            <span style={{ fontSize: "0.9rem", fontWeight: "bold", minWidth: "48px" }}>
              {currentTimeStr} s
            </span>
          </div>
        </div>
      </header>

      {/* 3D Viewer */}
      <div style={{ position: "relative", flex: 1, minHeight: 0 }}>
        <div ref={mountRef} style={{ width: "100%", height: "100%" }} />

        {/* Virtual Probe */}
        {probeInfo && (
          <div
            style={{
              position: "absolute",
              top: "16px",
              left: "16px",
              background: "rgba(15, 23, 42, 0.92)",
              padding: "12px 16px",
              borderRadius: "8px",
              border: "1px solid #38bdf8",
              pointerEvents: "none",
            }}
          >
            <div
              style={{
                fontSize: "0.75rem",
                color: "#38bdf8",
                fontWeight: "bold",
                marginBottom: "4px",
              }}
            >
              DUAL THERMO-FLUID PROBE
            </div>

            <div style={{ fontSize: "1.1rem", fontWeight: "bold" }}>
              Temp: {probeInfo.tempK.toFixed(1)} K (
              {(probeInfo.tempK - 273.15).toFixed(1)} °C)
            </div>

            <div
              style={{
                fontSize: "0.95rem",
                fontWeight: "bold",
                color: "#34d399",
                marginTop: "2px",
              }}
            >
              Flow Velocity: {probeInfo.velMs.toFixed(1)} m/s
            </div>

            <div style={{ fontSize: "0.75rem", color: "#cbd5e1", marginTop: "4px" }}>
              Coords: ({probeInfo.x}, {probeInfo.y}, {probeInfo.z})
            </div>
          </div>
        )}

        {/* Week 3 Inverse PINN Telemetry Audit Card */}
        <div style={{ position: "absolute", bottom: "20px", left: "20px", zIndex: 20 }}>
          <InverseTelemetry
            historyData={inverseHistory}
            apiOnline={apiOnline}
            discoveredAlpha={discoveredAlpha}
            currentTime={currentTime}
            sensorCount={sensors.length}
          />
        </div>

        {/* Color Legend */}
        <div
          style={{
            position: "absolute",
            bottom: "20px",
            right: "20px",
            background: "rgba(15, 23, 42, 0.88)",
            padding: "12px 16px",
            borderRadius: "8px",
            border: "1px solid #334155",
            pointerEvents: "none",
          }}
        >
          <div style={{ fontSize: "0.8rem", marginBottom: "6px", fontWeight: "bold" }}>
            {isVelocityView ? "Boundary Airflow Speed (m/s)" : "Blade Surface Temp (K)"}
          </div>

          <div
            style={{
              width: "190px",
              height: "12px",
              borderRadius: "4px",
              background: isVelocityView
                ? "linear-gradient(to right, #4f46e5, #06b6d4, #10b981, #eab308)"
                : "linear-gradient(to right, #0044ff, #00ffff, #00ff00, #ffff00, #ff0000)",
            }}
          />

          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              fontSize: "0.75rem",
              marginTop: "4px",
              color: "#cbd5e1",
            }}
          >
            <span>{isVelocityView ? "0 m/s" : "300 K"}</span>
            <span>{isVelocityView ? "60 m/s" : "750 K"}</span>
            <span>{isVelocityView ? "120 m/s" : "1200 K"}</span>
          </div>
        </div>
      </div>
    </div>
  );
}