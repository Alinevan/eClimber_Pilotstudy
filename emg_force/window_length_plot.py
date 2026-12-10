#!/usr/bin/env python3
"""Create an offline HTML scatter plot of climbing-window percentage differences.

Example:
    python -m emg_force.window_length_plot \
        --source /path/to/bilateral_comparison_tables \
        --output /path/to/window_length_percentage_difference_scatter.html
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .comparison_workbook import (
    include_in_summary_and_plots,
    load_rows,
    window_rows,
)


BWS_COLORS = {25: "#1f77b4", 50: "#ff7f0e", 75: "#2ca02c"}


def _plot_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    result = []
    for row in rows:
        value = row.get("percentage_difference_manual_minus_automatic")
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            continue
        result.append({
            "direction": str(row["direction"]),
            "bws_percent": int(str(row["bws_percent"])),
            "participant": str(row["participant"]),
            "percentage_difference": float(value),
        })
    return result


def _html(rows: list[dict[str, object]]) -> str:
    data = json.dumps(rows, ensure_ascii=True, separators=(",", ":"))
    return f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Climbing-window percentage differences</title>
  <style>
    :root {{
      color-scheme: light dark;
      --background: light-dark(#ffffff, #17191c);
      --foreground: light-dark(#202124, #f2f3f5);
      --muted: light-dark(#f5f6f7, #24272b);
      --muted-foreground: light-dark(#5f6368, #b4bac3);
      --border: light-dark(#d9dde2, #3a4048);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      background: var(--background);
      color: var(--foreground);
      font: 15px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    main {{ max-width: 1120px; margin: 0 auto; }}
    h1 {{ margin: 0; font-size: 22px; font-weight: 500; }}
    p {{ margin: 5px 0 16px; color: var(--muted-foreground); }}
    .interpretation {{ margin-top: -8px; }}
    .chart-wrap {{
      width: 100%;
      overflow: hidden;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--background);
    }}
    svg {{ display: block; width: 100%; height: auto; }}
    .grid {{ stroke: var(--border); stroke-width: 1; opacity: .65; }}
    .zero {{ stroke: var(--foreground); stroke-width: 1.2; opacity: .7; }}
    .axis {{ stroke: var(--foreground); stroke-width: 1.1; opacity: .75; }}
    .tick-label, .axis-label {{ fill: var(--muted-foreground); font-size: 13px; }}
    .axis-label {{ fill: var(--foreground); font-size: 14px; }}
    .point {{ stroke: var(--background); stroke-width: 1.5; cursor: pointer; }}
    .point:focus {{ stroke: var(--foreground); stroke-width: 2.5; outline: none; }}
    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px 22px;
      padding: 12px 16px 14px;
      border-top: 1px solid var(--border);
      color: var(--muted-foreground);
      font-size: 13px;
    }}
    .legend-group {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .legend-title {{ color: var(--foreground); font-weight: 500; margin-right: 2px; }}
    .legend-item {{ display: inline-flex; align-items: center; gap: 5px; }}
    .swatch {{ width: 11px; height: 11px; border-radius: 50%; display: inline-block; }}
    .shape {{ width: 12px; height: 12px; display: inline-block; color: var(--foreground); }}
    .shape.circle {{ border: 1.5px solid currentColor; border-radius: 50%; }}
    .shape.diamond {{ border: 1.5px solid currentColor; transform: rotate(45deg); width: 9px; height: 9px; margin: 0 2px; }}
    .tooltip {{
      position: fixed;
      display: none;
      z-index: 2;
      pointer-events: none;
      max-width: 260px;
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: var(--muted);
      color: var(--foreground);
      box-shadow: 0 4px 16px rgb(0 0 0 / 18%);
      font-size: 13px;
    }}
    .note {{ margin-top: 10px; font-size: 12px; color: var(--muted-foreground); }}
    @media (max-width: 650px) {{
      body {{ padding: 12px; }}
      h1 {{ font-size: 19px; }}
      .tick-label {{ font-size: 11px; }}
    }}
  </style>
</head>
<body>
  <main>
    <h1>Climbing-window length: manual versus automatic</h1>
    <p>Percentage difference for each participant and condition: (manual − automatic) / automatic × 100.</p>
    <p class="interpretation"><strong>Interpretation:</strong> negative values mean the semi-automatic/automatic pathway produced a longer climbing window than the manual pathway; positive values mean the manual pathway produced a longer window.</p>
    <div class="chart-wrap">
      <svg id="window-chart" viewBox="0 0 1100 650" role="img" aria-labelledby="chart-title chart-desc">
        <title id="chart-title">Scatter plot of climbing-window percentage differences</title>
        <desc id="chart-desc">Each point represents one participant and condition. Color identifies body-weight support and shape identifies climbing direction.</desc>
        <g id="chart-content"></g>
      </svg>
      <div class="legend" aria-label="Chart legend">
        <div class="legend-group">
          <span class="legend-title">BWS</span>
          <span class="legend-item"><span class="swatch" style="background:#1f77b4"></span>25%</span>
          <span class="legend-item"><span class="swatch" style="background:#ff7f0e"></span>50%</span>
          <span class="legend-item"><span class="swatch" style="background:#2ca02c"></span>75%</span>
        </div>
        <div class="legend-group">
          <span class="legend-title">Direction</span>
          <span class="legend-item"><span class="shape circle"></span>Horizontal</span>
          <span class="legend-item"><span class="shape diamond"></span>Vertical</span>
        </div>
      </div>
    </div>
    <div class="note">n = {len(rows)} participant-condition observations. Hover over or focus a point for its exact value.</div>
  </main>
  <div id="tooltip" class="tooltip" role="status" aria-live="polite"></div>
  <script>
    const rows = {data};
    const svg = document.getElementById("window-chart");
    const content = document.getElementById("chart-content");
    const tooltip = document.getElementById("tooltip");
    const NS = "http://www.w3.org/2000/svg";
    const width = 1100;
    const height = 650;
    const margin = {{ top: 30, right: 28, bottom: 105, left: 82 }};
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const categories = [
      ["horizontal", 25], ["horizontal", 50], ["horizontal", 75],
      ["vertical", 25], ["vertical", 50], ["vertical", 75]
    ];
    const colors = {{25: "#1f77b4", 50: "#ff7f0e", 75: "#2ca02c"}};
    const symbols = {{horizontal: "circle", vertical: "diamond"}};
    const categoryLabels = categories.map(([direction, bws]) => `${{direction[0].toUpperCase() + direction.slice(1)}} ${{bws}}%`);
    const values = rows.map(row => row.percentage_difference);
    const maxAbs = Math.max(1, ...values.map(value => Math.abs(value)));
    const niceStep = value => {{
      const exponent = 10 ** Math.floor(Math.log10(value));
      const fraction = value / exponent;
      const niceFraction = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10;
      return niceFraction * exponent;
    }};
    const tickStep = niceStep(maxAbs / 4);
    const limit = Math.ceil(maxAbs / tickStep) * tickStep;
    const yMin = -limit;
    const yMax = limit;
    const x = index => margin.left + ((index + 0.5) / categories.length) * plotWidth;
    const y = value => margin.top + (yMax - value) / (yMax - yMin) * plotHeight;
    const text = (xPos, yPos, value, className, anchor = "middle") => {{
      const node = document.createElementNS(NS, "text");
      node.setAttribute("x", xPos);
      node.setAttribute("y", yPos);
      node.setAttribute("class", className);
      node.setAttribute("text-anchor", anchor);
      node.textContent = value;
      content.appendChild(node);
    }};
    const line = (x1, y1, x2, y2, className) => {{
      const node = document.createElementNS(NS, "line");
      node.setAttribute("x1", x1); node.setAttribute("y1", y1);
      node.setAttribute("x2", x2); node.setAttribute("y2", y2);
      node.setAttribute("class", className);
      content.appendChild(node);
    }};
    const tickCount = Math.round(limit / tickStep);
    for (let i = -tickCount; i <= tickCount; i += 1) {{
      const value = i * tickStep;
      const yPos = y(value);
      line(margin.left, yPos, width - margin.right, yPos, Math.abs(value) < 1e-9 ? "zero" : "grid");
      text(margin.left - 10, yPos + 4, `${{value.toFixed(0)}}%`, "tick-label", "end");
    }}
    line(margin.left, margin.top, margin.left, height - margin.bottom, "axis");
    line(margin.left, height - margin.bottom, width - margin.right, height - margin.bottom, "axis");
    categories.forEach(([direction, bws], index) => {{
      const xPos = x(index);
      line(xPos, height - margin.bottom, xPos, height - margin.bottom + 5, "axis");
      text(xPos, height - margin.bottom + 24, categoryLabels[index], "tick-label");
    }});
    text(width / 2, height - 24, "Condition and BWS level", "axis-label");
    const yLabel = document.createElementNS(NS, "text");
    yLabel.setAttribute("transform", `translate(20 ${{height / 2}}) rotate(-90)`);
    yLabel.setAttribute("class", "axis-label");
    yLabel.setAttribute("text-anchor", "middle");
    yLabel.textContent = "Window-length percentage difference (%)";
    content.appendChild(yLabel);

    const groups = {{}};
    rows.forEach(row => {{
      const key = `${{row.direction}}-${{row.bws_percent}}`;
      if (!groups[key]) groups[key] = [];
      groups[key].push(row);
    }});
    Object.values(groups).forEach(group => {{
      group.sort((a, b) => a.participant.localeCompare(b.participant));
      group.forEach((row, index) => {{
        const categoryIndex = categories.findIndex(([direction, bws]) => direction === row.direction && bws === row.bws_percent);
        const offset = group.length === 1 ? 0 : -0.22 + (0.44 * index / (group.length - 1));
        const xPos = x(categoryIndex) + offset * (plotWidth / categories.length);
        const yPos = y(row.percentage_difference);
        const point = document.createElementNS(NS, symbols[row.direction] === "diamond" ? "rect" : "circle");
        if (symbols[row.direction] === "diamond") {{
          point.setAttribute("x", xPos - 6); point.setAttribute("y", yPos - 6);
          point.setAttribute("width", 12); point.setAttribute("height", 12);
          point.setAttribute("transform", `rotate(45 ${{xPos}} ${{yPos}})`);
        }} else {{
          point.setAttribute("cx", xPos); point.setAttribute("cy", yPos); point.setAttribute("r", 6);
        }}
        point.setAttribute("class", "point");
        point.setAttribute("fill", colors[row.bws_percent] || "#9467bd");
        point.setAttribute("tabindex", "0");
        point.setAttribute("role", "img");
        const label = `${{row.participant}}, ${{row.direction}}, BWS ${{row.bws_percent}}%: ${{row.percentage_difference.toFixed(1)}}%`;
        point.setAttribute("aria-label", label);
        point.addEventListener("mouseenter", event => showTooltip(event, label));
        point.addEventListener("mousemove", event => moveTooltip(event));
        point.addEventListener("mouseleave", hideTooltip);
        point.addEventListener("focus", event => showTooltip(event, label));
        point.addEventListener("blur", hideTooltip);
        content.appendChild(point);
      }});
    }});
    function showTooltip(event, label) {{
      tooltip.textContent = label;
      tooltip.style.display = "block";
      moveTooltip(event);
    }}
    function moveTooltip(event) {{
      const xPos = event.clientX ?? window.innerWidth / 2;
      const yPos = event.clientY ?? window.innerHeight / 2;
      tooltip.style.left = `${{Math.min(xPos + 12, window.innerWidth - tooltip.offsetWidth - 12)}}px`;
      tooltip.style.top = `${{Math.min(yPos + 12, window.innerHeight - tooltip.offsetHeight - 12)}}px`;
    }}
    function hideTooltip() {{ tooltip.style.display = "none"; }}
  </script>
</body>
</html>
'''


def write_plot(outcomes: list[dict[str, object]], output: Path) -> None:
    outcomes = [row for row in outcomes if include_in_summary_and_plots(row)]
    rows = _plot_rows(window_rows(outcomes))
    if not rows:
        raise SystemExit("No window-length percentage differences found")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_html(rows), encoding="utf-8")
    print(f"Saved window-length scatter plot to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    outcomes, _ = load_rows(args.source)
    write_plot(outcomes, args.output)


if __name__ == "__main__":
    main()
