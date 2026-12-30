
const PREDICTION_URL = "/deepxde_blade_predictions.json";

export async function loadPredictions() {
  const response = await fetch(PREDICTION_URL);

  if (!response.ok) {
    throw new Error(
      `Could not load DeepXDE predictions (${response.status})`
    );
  }

  const data = await response.json();

  if (
    !Array.isArray(data.vertices) ||
    !data.temperature_frames_K ||
    typeof data.temperature_frames_K !== "object"
  ) {
    throw new Error("Invalid DeepXDE prediction file format.");
  }

  if (data.vertices.length === 0) {
    throw new Error("Prediction file contains no blade vertices.");
  }

  const frameKeys = Object.keys(data.temperature_frames_K).sort(
    (a, b) => Number(a) - Number(b)
  );

  if (frameKeys.length === 0) {
    throw new Error("No temperature frames found.");
  }

  for (const key of frameKeys) {
    const frame = data.temperature_frames_K[key];

    if (
      !Array.isArray(frame) ||
      frame.length !== data.vertices.length ||
      !frame.every(Number.isFinite)
    ) {
      throw new Error(`Invalid temperature frame: ${key}`);
    }
  }

  return {
    metadata: data.metadata ?? {},
    vertices: data.vertices,
    frameKeys,
    temperatureFrames: data.temperature_frames_K,
  };
}
