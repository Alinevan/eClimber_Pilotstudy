#!/usr/bin/env python3
"""Create percentage-difference scatter plots for window length and EMG muscles."""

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


def _finite(value: object) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def _panels(
    outcomes: list[dict[str, object]],
    metric: str = "mean_envelope_normalized_percentage_change",
    measure: str = "Normalized mean-envelope percentage difference",
    include_window: bool = True,
) -> list[dict[str, object]]:
    outcomes = [row for row in outcomes if include_in_summary_and_plots(row)]
    panels = []
    if include_window:
        panels.append({
            "section": "Climbing-window length",
            "title": "Climbing-window length",
            "measure": "Window-length percentage difference",
            "reference_lines": False,
            "rows": [
                {
                    "direction": row["direction"],
                    "bws_percent": int(str(row["bws_percent"])),
                    "participant": str(row["participant"]),
                    "percentage_difference": value,
                }
                for row in window_rows(outcomes)
                if (value := _finite(
                    row.get("percentage_difference_manual_minus_automatic")
                )) is not None
            ],
        })

    muscles = sorted({str(row["muscle"]) for row in outcomes})
    for muscle in muscles:
        rows = []
        for row in outcomes:
            if str(row["muscle"]) != muscle:
                continue
            value = _finite(row.get(metric))
            if value is None:
                continue
            rows.append({
                "direction": row["direction"],
                "bws_percent": int(str(row["bws_percent"])),
                "participant": str(row["participant"]),
                "percentage_difference": value,
            })
        panels.append({
            "section": measure,
            "title": muscle,
            "measure": measure,
            "reference_lines": True,
            "rows": rows,
        })
    return panels


def _html(panels: list[dict[str, object]], title: str) -> str:
    data = json.dumps(panels, ensure_ascii=True, separators=(",", ":"))
    return '''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__TITLE__</title>
  <style>
    :root {
      color-scheme: light dark;
      --background: light-dark(#ffffff, #17191c);
      --foreground: light-dark(#202124, #f2f3f5);
      --muted: light-dark(#f5f6f7, #24272b);
      --muted-foreground: light-dark(#5f6368, #b4bac3);
      --border: light-dark(#d9dde2, #3a4048);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 24px;
      background: var(--background);
      color: var(--foreground);
      font: 15px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    main { max-width: 1120px; margin: 0 auto; }
    h1 { margin: 0; font-size: 22px; font-weight: 500; }
    h2 { margin: 0 0 10px; font-size: 19px; font-weight: 500; }
    h3 { margin: 0 0 5px; font-size: 18px; font-weight: 500; }
    p { margin: 5px 0 16px; color: var(--muted-foreground); }
    .interpretation { margin-top: -8px; }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 14px 22px;
      padding: 12px 16px;
      margin-bottom: 18px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--muted);
      color: var(--muted-foreground);
      font-size: 13px;
    }
    .legend-group { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .legend-title { color: var(--foreground); font-weight: 500; margin-right: 2px; }
    .legend-item { display: inline-flex; align-items: center; gap: 5px; }
    .swatch { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }
    .shape { width: 12px; height: 12px; display: inline-block; color: var(--foreground); }
    .shape.circle { border: 1.5px solid currentColor; border-radius: 50%; }
    .shape.diamond { border: 1.5px solid currentColor; transform: rotate(45deg); width: 9px; height: 9px; margin: 0 2px; }
    .panel { margin: 0 0 22px; }
    .panel-subtitle { margin: 0 0 6px; font-size: 13px; color: var(--muted-foreground); }
    .chart-wrap { width: 100%; overflow: hidden; border: 1px solid var(--border); border-radius: 8px; }
    svg { display: block; width: 100%; height: auto; }
    .grid { stroke: var(--border); stroke-width: 1; opacity: .65; }
    .reference { stroke: #8a5cf6; stroke-width: 1.2; stroke-dasharray: 6 5; opacity: .9; }
    .zero { stroke: var(--foreground); stroke-width: 1.2; opacity: .8; }
    .axis { stroke: var(--foreground); stroke-width: 1.1; opacity: .75; }
    .tick-label, .axis-label { fill: var(--muted-foreground); font-size: 13px; }
    .axis-label { fill: var(--foreground); font-size: 14px; }
    .point { stroke: var(--background); stroke-width: 1.5; cursor: pointer; }
    .point:focus { stroke: var(--foreground); stroke-width: 2.5; outline: none; }
    .tooltip {
      position: fixed;
      display: none;
      z-index: 2;
      pointer-events: none;
      max-width: 280px;
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: var(--muted);
      color: var(--foreground);
      box-shadow: 0 4px 16px rgb(0 0 0 / 18%);
      font-size: 13px;
    }
    @media (max-width: 650px) {
      body { padding: 12px; }
      h1 { font-size: 19px; }
      .tick-label { font-size: 11px; }
    }
  </style>
</head>
<body>
  <main>
    <h1>__TITLE__</h1>
    <p class="interpretation"><strong>Interpretation:</strong> negative values mean the semi-automatic/automatic pathway produced a larger EMG value than the manual pathway; positive values mean the manual pathway produced a larger value.</p>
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
    <div id="panels"></div>
  </main>
  <div id="tooltip" class="tooltip" role="status" aria-live="polite"></div>
  <script>
    const panels = __DATA__;
    const panelRoot = document.getElementById("panels");
    const tooltip = document.getElementById("tooltip");
    const NS = "http://www.w3.org/2000/svg";
    const width = 1100;
    const height = 470;
    const margin = { top: 24, right: 28, bottom: 105, left: 82 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const categories = [
      ["horizontal", 25], ["horizontal", 50], ["horizontal", 75],
      ["vertical", 25], ["vertical", 50], ["vertical", 75]
    ];
    const colors = {25: "#1f77b4", 50: "#ff7f0e", 75: "#2ca02c"};
    const symbols = {horizontal: "circle", vertical: "diamond"};
    const categoryLabels = categories.map(([direction, bws]) => `${direction[0].toUpperCase() + direction.slice(1)} ${bws}%`);

    function svgText(parent, xPos, yPos, value, className, anchor = "middle") {
      const node = document.createElementNS(NS, "text");
      node.setAttribute("x", xPos); node.setAttribute("y", yPos);
      node.setAttribute("class", className); node.setAttribute("text-anchor", anchor);
      node.textContent = value; parent.appendChild(node);
    }
    function svgLine(parent, x1, y1, x2, y2, className) {
      const node = document.createElementNS(NS, "line");
      node.setAttribute("x1", x1); node.setAttribute("y1", y1);
      node.setAttribute("x2", x2); node.setAttribute("y2", y2);
      node.setAttribute("class", className); parent.appendChild(node);
    }
    function showTooltip(event, label) {
      tooltip.textContent = label; tooltip.style.display = "block";
      const xPos = event.clientX ?? window.innerWidth / 2;
      const yPos = event.clientY ?? window.innerHeight / 2;
      tooltip.style.left = `${Math.min(xPos + 12, window.innerWidth - tooltip.offsetWidth - 12)}px`;
      tooltip.style.top = `${Math.min(yPos + 12, window.innerHeight - tooltip.offsetHeight - 12)}px`;
    }
    function hideTooltip() { tooltip.style.display = "none"; }

    panels.forEach(panel => {
      const section = document.createElement("section");
      section.className = "panel";
      const heading = document.createElement("h2");
      heading.textContent = panel.title;
      section.appendChild(heading);
      const subtitle = document.createElement("p");
      subtitle.className = "panel-subtitle";
      subtitle.textContent = panel.measure;
      section.appendChild(subtitle);
      const wrapper = document.createElement("div");
      wrapper.className = "chart-wrap";
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
      svg.setAttribute("role", "img");
      svg.setAttribute("aria-label", `${panel.title} percentage-difference scatter plot`);
      const content = document.createElementNS(NS, "g");
      svg.appendChild(content); wrapper.appendChild(svg); section.appendChild(wrapper);
      panelRoot.appendChild(section);

      const values = panel.rows.map(row => row.percentage_difference);
      const referenceValues = panel.reference_lines ? [-5, 5] : [0];
      const maxAbs = Math.max(1, ...referenceValues.map(value => Math.abs(value)), ...values.map(value => Math.abs(value)));
      const niceStep = value => {
        const exponent = 10 ** Math.floor(Math.log10(value));
        const fraction = value / exponent;
        const niceFraction = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10;
        return niceFraction * exponent;
      };
      const tickStep = niceStep(maxAbs / 4);
      const limit = Math.ceil(maxAbs / tickStep) * tickStep;
      const yMin = -limit;
      const yMax = limit;
      const x = index => margin.left + ((index + 0.5) / categories.length) * plotWidth;
      const y = value => margin.top + (yMax - value) / (yMax - yMin) * plotHeight;
      const tickCount = Math.round(limit / tickStep);
      for (let i = -tickCount; i <= tickCount; i += 1) {
        const value = i * tickStep;
        const yPos = y(value);
        svgLine(content, margin.left, yPos, width - margin.right, yPos, Math.abs(value) < 1e-9 ? "zero" : "grid");
        svgText(content, margin.left - 10, yPos + 4, `${value.toFixed(0)}%`, "tick-label", "end");
      }
      if (panel.reference_lines) {
        [-5, 5].forEach(value => svgLine(content, margin.left, y(value), width - margin.right, y(value), "reference"));
      }
      svgLine(content, margin.left, margin.top, margin.left, height - margin.bottom, "axis");
      svgLine(content, margin.left, height - margin.bottom, width - margin.right, height - margin.bottom, "axis");
      categories.forEach(([direction, bws], index) => {
        const xPos = x(index);
        svgLine(content, xPos, height - margin.bottom, xPos, height - margin.bottom + 5, "axis");
        svgText(content, xPos, height - margin.bottom + 24, categoryLabels[index], "tick-label");
      });
      svgText(content, width / 2, height - 24, "Condition and BWS level", "axis-label");
      const yLabel = document.createElementNS(NS, "text");
      yLabel.setAttribute("transform", `translate(20 ${height / 2}) rotate(-90)`);
      yLabel.setAttribute("class", "axis-label"); yLabel.setAttribute("text-anchor", "middle");
      yLabel.textContent = "Percentage difference (%)"; content.appendChild(yLabel);

      const groups = {};
      panel.rows.forEach(row => {
        const key = `${row.direction}-${row.bws_percent}`;
        if (!groups[key]) groups[key] = [];
        groups[key].push(row);
      });
      Object.values(groups).forEach(group => {
        group.sort((a, b) => a.participant.localeCompare(b.participant));
        group.forEach((row, index) => {
          const categoryIndex = categories.findIndex(([direction, bws]) => direction === row.direction && bws === row.bws_percent);
          const offset = group.length === 1 ? 0 : -0.22 + (0.44 * index / (group.length - 1));
          const xPos = x(categoryIndex) + offset * (plotWidth / categories.length);
          const yPos = y(row.percentage_difference);
          const point = document.createElementNS(NS, symbols[row.direction] === "diamond" ? "rect" : "circle");
          if (symbols[row.direction] === "diamond") {
            point.setAttribute("x", xPos - 6); point.setAttribute("y", yPos - 6);
            point.setAttribute("width", 12); point.setAttribute("height", 12);
            point.setAttribute("transform", `rotate(45 ${xPos} ${yPos})`);
          } else {
            point.setAttribute("cx", xPos); point.setAttribute("cy", yPos); point.setAttribute("r", 6);
          }
          point.setAttribute("class", "point"); point.setAttribute("fill", colors[row.bws_percent] || "#9467bd");
          point.setAttribute("tabindex", "0"); point.setAttribute("role", "img");
          const label = `${row.participant}, ${row.direction}, BWS ${row.bws_percent}%: ${row.percentage_difference.toFixed(1)}%`;
          point.setAttribute("aria-label", label);
          point.addEventListener("mouseenter", event => showTooltip(event, label));
          point.addEventListener("mousemove", event => showTooltip(event, label));
          point.addEventListener("mouseleave", hideTooltip);
          point.addEventListener("focus", event => showTooltip(event, label));
          point.addEventListener("blur", hideTooltip);
          content.appendChild(point);
        });
      });
    });
  </script>
</body>
</html>
'''.replace("__TITLE__", title).replace("__DATA__", data)


def write_plot(
    outcomes: list[dict[str, object]],
    output: Path,
    metric: str = "mean_envelope_normalized_percentage_change",
    measure: str = "Normalized mean-envelope percentage difference",
    include_window: bool = False,
    title: str | None = None,
) -> None:
    panels = _panels(
        outcomes,
        metric=metric,
        measure=measure,
        include_window=include_window,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_html(panels, title or measure), encoding="utf-8")
    print(f"Saved percentage-difference plots to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    outcomes, _ = load_rows(args.source)
    write_plot(outcomes, args.output)


if __name__ == "__main__":
    main()
