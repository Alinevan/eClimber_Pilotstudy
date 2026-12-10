"""Force-only summary figures for the final participant outputs."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .plotting import color_for


def _condition_label(direction, bws):
    return f"{direction.capitalize()} {int(bws)}%"


def _force_hover_template():
    return (
        "%{customdata[3]} · %{customdata[4]} %{customdata[5]}%"
        "<br>Nominal: %{customdata[0]:.1f} N"
        "<br>Mean: %{y:.1f} N"
        "<br>SD: %{customdata[1]:.1f} N"
        "<br>CV: %{customdata[2]:.1f}%"
        "<extra></extra>"
    )


def _ratio_hover_template():
    return (
        "%{customdata[3]} · %{customdata[4]} %{customdata[5]}%"
        "<br>Actual / nominal: %{y:.1f}%"
        "<br>Nominal: %{customdata[0]:.1f} N"
        "<br>Mean: %{customdata[6]:.1f} N"
        "<extra></extra>"
    )


def _cv_hover_template():
    return (
        "%{customdata[3]} · %{customdata[4]} %{customdata[5]}%"
        "<br>CV: %{y:.1f}%"
        "<br>Mean force: %{customdata[6]:.1f} N"
        "<br>Nominal: %{customdata[0]:.1f} N"
        "<extra></extra>"
    )


def _condition_positions(rows, aggregate):
    """Return ordered condition labels and x positions for dot panels."""
    condition_keys = list(dict.fromkeys(
        (direction, int(bws))
        for direction, bws in rows[["direction", "bws_percent"]].itertuples(
            index=False, name=None
        )
    ))
    positions = {key: float(index) for index, key in enumerate(condition_keys)}
    labels = [_condition_label(*key) for key in condition_keys]

    participant_ids = sorted(rows["participant"].astype(str).unique())
    if aggregate and len(participant_ids) > 1:
        offsets = dict(zip(
            participant_ids,
            np.linspace(-0.18, 0.18, len(participant_ids)),
        ))
    else:
        offsets = {participant_ids[0]: 0.0} if participant_ids else {}

    x_positions = []
    for row in rows.itertuples():
        key = (row.direction, int(row.bws_percent))
        x_positions.append(positions[key] + offsets.get(str(row.participant), 0.0))
    return labels, x_positions


def make_force_figure(force_outcomes, participant=None, aggregate=False):
    """Return a three-panel force summary: target, SD, and CV.

    The first panel shows mean force as a percentage of the participant's
    condition-specific nominal target. The second compares mean and nominal
    force directly and adds within-window SD as error bars. The third shows
    force CV, which is variability relative to the measured mean.
    """
    if force_outcomes is None or force_outcomes.empty:
        figure = go.Figure()
        figure.update_layout(title="Force summary: no outcomes available")
        return figure

    rows = force_outcomes.copy()
    rows["direction"] = rows["direction"].astype(str)
    rows["bws_percent"] = rows["bws_percent"].astype(int)
    rows = rows.sort_values(["direction", "bws_percent", "participant"]).reset_index(drop=True)
    labels, x_positions = _condition_positions(rows, aggregate)
    rows["condition_label"] = [
        _condition_label(row.direction, row.bws_percent)
        for row in rows.itertuples()
    ]
    rows["plot_x"] = x_positions
    participant_label = (
        "All participants" if aggregate
        else participant or str(rows.iloc[0].get("participant", ""))
    )

    figure = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.12,
        subplot_titles=(
            "1. Target attainment",
            "2. Mean force versus nominal target (with SD)",
            "3. Force coefficient of variation (CV)",
        ),
    )

    for direction, symbol in (("horizontal", "circle"), ("vertical", "diamond")):
        subset = rows[rows["direction"] == direction]
        if subset.empty:
            continue
        x_for_subset = subset["plot_x"].to_numpy()
        customdata = subset[[
            "nominal_force_N", "force_SD_N", "force_CV_percent",
        ]].copy()
        customdata["participant"] = subset["participant"].astype(str).to_numpy()
        customdata["direction"] = subset["direction"].astype(str).to_numpy()
        customdata["bws_percent"] = subset["bws_percent"].to_numpy()
        customdata["mean_force_N"] = subset["mean_force_N"].to_numpy()
        customdata = customdata.to_numpy()
        common = dict(
            name=direction.capitalize(),
            legendgroup=direction,
            marker=dict(
                color=[color_for(value) for value in subset["bws_percent"]],
                symbol=symbol,
                size=11,
                line=dict(width=1, color="#444444"),
            ),
            customdata=customdata,
        )
        figure.add_trace(go.Scatter(
            x=x_for_subset,
            y=100.0 * subset["actual_to_nominal_ratio"],
            mode="markers",
            hovertemplate=_ratio_hover_template(),
            showlegend=True,
            **common,
        ), row=1, col=1)

        figure.add_trace(go.Scatter(
            x=subset["nominal_force_N"],
            y=subset["mean_force_N"],
            mode="markers",
            error_y=dict(
                type="data",
                array=subset["force_SD_N"],
                visible=True,
                thickness=1.2,
                width=5,
            ),
            hovertemplate=_force_hover_template(),
            showlegend=False,
            **common,
        ), row=2, col=1)

        figure.add_trace(go.Scatter(
            x=x_for_subset,
            y=subset["force_CV_percent"],
            mode="markers",
            marker=dict(
                color=[color_for(value) for value in subset["bws_percent"]],
                symbol=symbol,
                size=11,
                line=dict(width=1, color="#444444"),
            ),
            name=direction.capitalize(),
            legendgroup=direction,
            showlegend=False,
            customdata=customdata,
            hovertemplate=_cv_hover_template(),
        ), row=3, col=1)

    min_force = float(rows["nominal_force_N"].min())
    max_force = float(rows["nominal_force_N"].max())
    pad = max((max_force - min_force) * 0.08, 10.0)
    line_min = max(0.0, min_force - pad)
    line_max = max_force + pad
    figure.add_trace(go.Scatter(
        x=[line_min, line_max],
        y=[line_min, line_max],
        mode="lines",
        name="Exact agreement",
        line=dict(color="#555555", dash="dash", width=1.2),
        hoverinfo="skip",
    ), row=2, col=1)

    figure.add_hline(
        y=100.0,
        row=1,
        col=1,
        line_dash="dash",
        line_color="#555555",
        annotation_text="Nominal target",
        annotation_position="top left",
    )

    figure.update_yaxes(title_text="Mean / nominal (%)", row=1, col=1)
    figure.update_xaxes(
        title_text="Condition",
        tickmode="array",
        tickvals=list(range(len(labels))),
        ticktext=labels,
        range=[-0.5, len(labels) - 0.5],
        row=1,
        col=1,
        tickangle=-25,
    )
    figure.update_xaxes(title_text="Nominal force (N)", row=2, col=1)
    figure.update_yaxes(title_text="Mean force (N)", row=2, col=1)
    figure.update_xaxes(
        title_text="Condition",
        tickmode="array",
        tickvals=list(range(len(labels))),
        ticktext=labels,
        range=[-0.5, len(labels) - 0.5],
        row=3,
        col=1,
        tickangle=-25,
    )
    figure.update_yaxes(title_text="CV (%)", row=3, col=1)
    figure.update_layout(
        title=dict(
            text=f"{participant_label} force outcomes",
            x=0.5,
            xanchor="center",
        ),
        height=1250,
        template="plotly_white",
        hovermode="closest",
        legend=dict(
            title=dict(text="Direction"),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
        ),
        margin=dict(t=145, r=40, b=80, l=75),
    )
    return figure


def make_force_summary_figure(force_outcomes):
    """Return the all-participant force summary figure."""
    return make_force_figure(force_outcomes, aggregate=True)
