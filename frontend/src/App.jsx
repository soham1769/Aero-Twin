
import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

function tempToColor(tempK, minK, maxK) {
  const t = Math.max(
    0,
    Math.min(1, (tempK - minK) / (maxK - minK))
  );

  const color = new THREE.Color();
  color.setHSL((1.0 - t) * 0.66, 1.0, 0.5);

  return color;
}

export default function App() {
  const mountRef = useRef(null);
  const meshRef = useRef(null);

  const [bladeData, setBladeData] = useState(null);
  const [frameIndex, setFrameIndex] = useState(0);
  const [isPlaying, setIsPlaying] = useState(true);
  const [viewMode, setViewMode] = useState("surface");
  const [probeInfo, setProbeInfo] = useState(null);

  // Load PINN prediction data
  useEffect(() => {
    fetch("/blade_week1_predictions.json")
      .then((res) => res.json())
      .then((data) => {
        setBladeData(data);
        setFrameIndex(data.metadata.timesteps_sec.length - 1);
      })
      .catch((err) =>
        console.error("Failed to load PINN JSON:", err)
      );
  }, []);

  // Animation timer
  useEffect(() => {
    if (!isPlaying || !bladeData) return;

    const totalFrames = bladeData.metadata.timesteps_sec.length;

    const interval = setInterval(() => {
      setFrameIndex((prev) => (prev + 1) % totalFrames);
    }, 220);

    return () => clearInterval(interval);
  }, [isPlaying, bladeData]);

  // Initialize Three.js scene
  useEffect(() => {
    if (!bladeData || !mountRef.current) return;

    const container = mountRef.current;
    const width = container.clientWidth;
    const height = container.clientHeight;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0f19);

    const camera = new THREE.PerspectiveCamera(
      45,
      width / height,
      0.1,
      100
    );

    camera.position.set(1.9, 1.35, 2.3);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
    });

    renderer.setSize(width, height);
    renderer.setPixelRatio(window.devicePixelRatio);

    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(
      camera,
      renderer.domElement
    );

    controls.enableDamping = true;

    scene.add(new THREE.AmbientLight(0xffffff, 0.65));

    const dirLight1 = new THREE.DirectionalLight(
      0xffffff,
      0.9
    );

    dirLight1.position.set(3, 5, 4);
    scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(
      0x93c5fd,
      0.4
    );

    dirLight2.position.set(-3, -2, -4);
    scene.add(dirLight2);

    const grid = new THREE.GridHelper(
      4,
      20,
      0x334155,
      0x1e293b
    );

    grid.position.y = -0.5;
    scene.add(grid);

    scene.add(new THREE.AxesHelper(1.1));

    [-0.6, 0.0, 0.6].forEach((zOffset) => {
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

    vertices.forEach((v, i) => {
      positions[i * 3] = v[0];
      positions[i * 3 + 1] = v[1];
      positions[i * 3 + 2] = v[2];
    });

    const indices = [];

    for (let s = 0; s < nSpan - 1; s++) {
      for (let side = 0; side < 2; side++) {
        for (let c = 0; c < nChord - 1; c++) {
          const row1 =
            s * (2 * nChord) + side * nChord + c;

          const row2 =
            (s + 1) * (2 * nChord) + side * nChord + c;

          indices.push(row1, row2, row1 + 1);
          indices.push(row1 + 1, row2, row2 + 1);
        }
      }
    }

    const geometry = new THREE.BufferGeometry();

    geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(positions, 3)
    );

    geometry.setAttribute(
      "color",
      new THREE.BufferAttribute(colors, 3)
    );

    geometry.setIndex(indices);
    geometry.computeVertexNormals();

    const surfaceMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.35,
      metalness: 0.25,
      side: THREE.DoubleSide,
    });

    const bladeMesh = new THREE.Mesh(
      geometry,
      surfaceMat
    );

    scene.add(bladeMesh);

    const pointsMat = new THREE.PointsMaterial({
      size: 0.04,
      vertexColors: true,
    });

    const bladePoints = new THREE.Points(
      geometry,
      pointsMat
    );

    bladePoints.visible = false;
    scene.add(bladePoints);

    meshRef.current = {
      geometry,
      surfaceMat,
      bladeMesh,
      bladePoints,
    };

    // Virtual thermal probe
    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();

    const onMouseMove = (event) => {
      const rect =
        renderer.domElement.getBoundingClientRect();

      mouse.x =
        ((event.clientX - rect.left) / rect.width) * 2 - 1;

      mouse.y =
        -((event.clientY - rect.top) / rect.height) * 2 + 1;

      raycaster.setFromCamera(mouse, camera);

      const hits = raycaster.intersectObject(bladeMesh);

      if (hits.length > 0) {
        const hit = hits[0];
        const vIdx = hit.face.a;

        const currTemps = meshRef.current?.currentTemps;

        if (currTemps) {
          setProbeInfo({
            x: hit.point.x.toFixed(2),
            y: hit.point.y.toFixed(2),
            z: hit.point.z.toFixed(2),
            tempK: currTemps[vIdx],
          });
        }
      } else {
        setProbeInfo(null);
      }
    };

    renderer.domElement.addEventListener(
      "mousemove",
      onMouseMove
    );

    // Render loop
    let animId;

    const animate = () => {
      animId = requestAnimationFrame(animate);

      controls.update();
      renderer.render(scene, camera);
    };

    animate();

    // Resize handler
    const handleResize = () => {
      if (!container) return;

      camera.aspect =
        container.clientWidth / container.clientHeight;

      camera.updateProjectionMatrix();

      renderer.setSize(
        container.clientWidth,
        container.clientHeight
      );
    };

    window.addEventListener("resize", handleResize);

    // Cleanup
    return () => {
      cancelAnimationFrame(animId);

      window.removeEventListener(
        "resize",
        handleResize
      );

      renderer.domElement.removeEventListener(
        "mousemove",
        onMouseMove
      );

      controls.dispose();
      geometry.dispose();
      surfaceMat.dispose();
      pointsMat.dispose();
      renderer.dispose();

      if (container.contains(renderer.domElement)) {
        container.removeChild(renderer.domElement);
      }

      meshRef.current = null;
    };
  }, [bladeData]);

  // Update blade temperature colors
  useEffect(() => {
    if (!bladeData || !meshRef.current) return;

    const {
      geometry,
      surfaceMat,
      bladeMesh,
      bladePoints,
    } = meshRef.current;

    const timeKey =
      bladeData.metadata.timesteps_sec[frameIndex].toFixed(1);

    const temps =
      bladeData.temperature_frames_K[timeKey];

    if (!temps) return;

    meshRef.current.currentTemps = temps;

    const colorAttr = geometry.getAttribute("color");

    for (let i = 0; i < temps.length; i++) {
      const c = tempToColor(
        temps[i],
        bladeData.metadata.temp_min_K,
        bladeData.metadata.temp_max_K
      );

      colorAttr.setXYZ(i, c.r, c.g, c.b);
    }

    colorAttr.needsUpdate = true;

    bladeMesh.visible = viewMode !== "points";
    surfaceMat.wireframe = viewMode === "wireframe";
    bladePoints.visible = viewMode === "points";
  }, [bladeData, frameIndex, viewMode]);

  // Timeline information
  const timesteps =
    bladeData?.metadata?.timesteps_sec || [];

  const currentTimeStr =
    timesteps[frameIndex]?.toFixed(1) || "0.0";

  // Virtual thermal probe HUD
  const probeHud = probeInfo
    ? React.createElement(
        "div",
        {
          style: {
            position: "absolute",
            top: "16px",
            left: "16px",
            background: "rgba(15, 23, 42, 0.9)",
            padding: "12px 16px",
            borderRadius: "8px",
            border: "1px solid #38bdf8",
          },
        },
        React.createElement(
          "div",
          {
            style: {
              fontSize: "0.75rem",
              color: "#38bdf8",
              fontWeight: "bold",
              marginBottom: "4px",
            },
          },
          "VIRTUAL THERMAL PROBE"
        ),
        React.createElement(
          "div",
          {
            style: {
              fontSize: "1.2rem",
              fontWeight: "bold",
            },
          },
          `${probeInfo.tempK.toFixed(1)} K (${(
            probeInfo.tempK - 273.15
          ).toFixed(1)} °C)`
        ),
        React.createElement(
          "div",
          {
            style: {
              fontSize: "0.75rem",
              color: "#cbd5e1",
              marginTop: "4px",
            },
          },
          `Coords: (${probeInfo.x}, ${probeInfo.y}, ${probeInfo.z})`
        )
      )
    : null;

  // Temperature legend HUD
  const legendHud = React.createElement(
    "div",
    {
      style: {
        position: "absolute",
        bottom: "20px",
        right: "20px",
        background: "rgba(15, 23, 42, 0.85)",
        padding: "12px 16px",
        borderRadius: "8px",
        border: "1px solid #334155",
      },
    },
    React.createElement(
      "div",
      {
        style: {
          fontSize: "0.8rem",
          marginBottom: "6px",
          fontWeight: "bold",
        },
      },
      "Blade Surface Temp (K)"
    ),
    React.createElement("div", {
      style: {
        width: "180px",
        height: "12px",
        borderRadius: "4px",
        background:
          "linear-gradient(to right, #0044ff, #00ffff, #00ff00, #ffff00, #ff0000)",
      },
    }),
    React.createElement(
      "div",
      {
        style: {
          display: "flex",
          justifyContent: "space-between",
          fontSize: "0.75rem",
          marginTop: "4px",
          color: "#cbd5e1",
        },
      },
      React.createElement("span", null, "300 K"),
      React.createElement("span", null, "750 K"),
      React.createElement("span", null, "1200 K")
    )
  );

  // Main UI
  return React.createElement(
    "div",
    {
      style: {
        width: "100vw",
        height: "100vh",
        display: "flex",
        flexDirection: "column",
        background: "#0b0f19",
        color: "#f8fafc",
        fontFamily: "sans-serif",
      },
    },

    // Header
    React.createElement(
      "header",
      {
        style: {
          padding: "12px 24px",
          borderBottom: "1px solid #1e293b",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "12px",
        },
      },

      // Title and information
      React.createElement(
        "div",
        null,
        React.createElement(
          "h2",
          {
            style: {
              margin: 0,
              fontSize: "1.1rem",
            },
          },
          "AeroTwin — 3D Turbine Blade Thermal Digital Twin"
        ),
        React.createElement(
          "span",
          {
            style: {
              fontSize: "0.8rem",
              color: "#94a3b8",
            },
          },
          `PINN 3D Heat Solver • ${
            bladeData
              ? bladeData.metadata.num_vertices + " Nodes"
              : "Loading..."
          } • Hover blade to inspect temperature`
        )
      ),

      // Controls
      React.createElement(
        "div",
        {
          style: {
            display: "flex",
            alignItems: "center",
            gap: "14px",
          },
        },

        // View mode buttons
        React.createElement(
          "div",
          {
            style: {
              display: "flex",
              background: "#1e293b",
              borderRadius: "6px",
              padding: "2px",
              border: "1px solid #334155",
            },
          },

          ["surface", "wireframe", "points"].map((mode) =>
            React.createElement(
              "button",
              {
                key: mode,
                onClick: () => setViewMode(mode),
                style: {
                  padding: "5px 10px",
                  borderRadius: "4px",
                  border: "none",
                  cursor: "pointer",
                  fontSize: "0.8rem",
                  textTransform: "capitalize",
                  background:
                    viewMode === mode
                      ? "#3b82f6"
                      : "transparent",
                  color:
                    viewMode === mode
                      ? "#fff"
                      : "#94a3b8",
                },
              },
              mode
            )
          )
        ),

        // Play / Pause button
        React.createElement(
          "button",
          {
            onClick: () => setIsPlaying(!isPlaying),
            style: {
              padding: "6px 14px",
              borderRadius: "6px",
              border: "none",
              cursor: "pointer",
              fontWeight: "bold",
              background: isPlaying
                ? "#ef4444"
                : "#10b981",
              color: "#fff",
            },
          },
          isPlaying ? "Pause" : "Play"
        ),

        // Timeline slider
        React.createElement(
          "div",
          {
            style: {
              display: "flex",
              alignItems: "center",
              gap: "8px",
            },
          },

          React.createElement("input", {
            type: "range",
            min: 0,
            max: Math.max(0, timesteps.length - 1),
            value: frameIndex,
            disabled: !bladeData,
            onChange: (e) => {
              setIsPlaying(false);
              setFrameIndex(Number(e.target.value));
            },
            style: {
              width: "130px",
              cursor: "pointer",
            },
          }),

          React.createElement(
            "span",
            {
              style: {
                fontSize: "0.9rem",
                fontWeight: "bold",
                minWidth: "48px",
              },
            },
            `${currentTimeStr} s`
          )
        )
      )
    ),

    // 3D Viewer
    React.createElement(
      "div",
      {
        style: {
          position: "relative",
          flex: 1,
          minHeight: 0,
        },
      },

      React.createElement("div", {
        ref: mountRef,
        style: {
          width: "100%",
          height: "100%",
        },
      }),

      probeHud,
      legendHud
    )
  );
}
