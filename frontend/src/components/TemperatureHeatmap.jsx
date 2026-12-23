
import { useEffect, useRef } from "react";


export default function TemperatureHeatmap({ temperatures }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !temperatures?.length) return;

    // The current blade surface contains 4,000 points.
    // Display these in an 80 x 50 heatmap grid.
    const columns = 50;
    const rows = Math.ceil(temperatures.length / columns);

    canvas.width = columns;
    canvas.height = rows;

    const context = canvas.getContext("2d");
    const image = context.createImageData(columns, rows);

    temperatures.forEach((value, index) => {
      const x = index % columns;
      const y = Math.floor(index / columns);
      const normalized = Math.max(0, Math.min(1, (value - 300) / 900));

      const hue = (1 - normalized) * 240;
      const c = 1;
      const h = hue / 60;
      const xColor = c * (1 - Math.abs((h % 2) - 1));

      let r = 0;
      let g = 0;
      let b = 0;

      if (h < 1) [r, g, b] = [c, xColor, 0];
      else if (h < 2) [r, g, b] = [xColor, c, 0];
      else if (h < 3) [r, g, b] = [0, c, xColor];
      else if (h < 4) [r, g, b] = [0, xColor, c];
      else if (h < 5) [r, g, b] = [xColor, 0, c];
      else [r, g, b] = [c, 0, xColor];

      const offset = (y * columns + x) * 4;

      image.data[offset] = Math.round(r * 255);
      image.data[offset + 1] = Math.round(g * 255);
      image.data[offset + 2] = Math.round(b * 255);
      image.data[offset + 3] = 255;
    });

    context.putImageData(image, 0, 0);
  }, [temperatures]);

  return (
    <div className="heatmap-container">
      <canvas
        ref={canvasRef}
        className="temperature-heatmap"
        aria-label="Blade temperature heatmap"
      />
      <div className="heatmap-labels">
        <span>300 K · Cool</span>
        <span>1200 K · Hot</span>
      </div>
    </div>
  );
}
