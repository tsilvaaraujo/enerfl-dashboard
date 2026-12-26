import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import holoviews as hv
import hvplot.pandas  # noqa: F401
import pandas as pd
import panel as pn

from enerfl_dashboard.data import (
    FAMILY_ORDER,
    algorithm_totals,
    family_of,
    load_stage_times,
    phase_shares,
)

pn.extension(sizing_mode="stretch_width")
hv.extension("bokeh")

FAMILY_COLORS = {
    "baseline": "#8C98A4",
    "server-side": "#5B8DEF",
    "client-side": "#F08A5D",
    "communication": "#3FB8AF",
    "other": "#B983FF",
}


def family_legend(families: list[str]) -> pn.pane.HTML:
    items = "".join(
        '<span style="display:inline-block;margin-right:16px;">'
        '<span style="display:inline-block;width:12px;height:12px;'
        f"background:{FAMILY_COLORS[name]};border-radius:2px;margin-right:6px;"
        '"></span>'
        f"{name}</span>"
        for name in families
    )
    return pn.pane.HTML(
        f'<div style="font-size:13px;color:#555;">{items}</div>', height=26
    )


def overview_bar(totals: pd.DataFrame, model: str) -> hv.Bars:
    """One bar per algorithm with its total client time, colored by algorithm
    family. Tap selects a bar, which stays highlighted while the others dim."""
    sub = totals[totals["model"] == model].copy()
    sub["family"] = sub["algorithm"].map(family_of)
    sub = sub.sort_values("seconds", ascending=False)
    ymax = float(sub["seconds"].max()) if len(sub) else 1.0
    bar = sub.hvplot.bar(
        x="algorithm",
        y="seconds",
        rot=45,
        height=380,
        responsive=True,
        xlabel="",
        ylabel="client seconds (sum over rounds)",
        title=f"Total client time per algorithm - {model}",
        hover_cols=["family", "seconds"],
    )
    return bar.opts(
        color=hv.dim("family").categorize(FAMILY_COLORS),
        tools=["tap", "hover"],
        active_tools=["tap"],
        line_color=None,
        shared_axes=False,
        ylim=(0, ymax * 1.15),
        nonselection_alpha=0.3,
        toolbar="above",
    )


def detail_chart(shares: pd.DataFrame, model: str, algorithm: str) -> hv.Bars:
    """Horizontal phase breakdown for one algorithm, each bar labeled with its
    share of client time and colored by the algorithm's family."""
    sub = shares[
        (shares["model"] == model) & (shares["algorithm"] == algorithm)
    ].copy()
    sub = sub.sort_values("seconds", ascending=True)
    sub["label"] = (
        sub["pct"].round(1).astype(str)
        + "%  "
        + sub["stage"]
        + " ("
        + sub["phase"]
        + ")"
    )
    xmax = float(sub["seconds"].max()) if len(sub) else 1.0
    return sub.hvplot.barh(
        x="label",
        y="seconds",
        color=FAMILY_COLORS[family_of(algorithm)],
        legend=False,
        height=380,
        responsive=True,
        xlabel="seconds (sum over rounds)",
        ylabel="",
        title=f"Phase breakdown - {algorithm} ({model})",
        hover_cols=["pct"],
    ).opts(
        line_color=None,
        shared_axes=False,
        xlim=(0, xmax * 1.1),
        toolbar="above",
    )


def build_app(root: str) -> pn.Column:
    df = load_stage_times(root)
    if df.empty:
        return pn.Column(
            pn.pane.Alert(
                f"No metrics_*.csv runs found under {root!r}. "
                "Point ENERFL_RESULTS at a results directory.",
                alert_type="warning",
            )
        )

    totals = algorithm_totals(df)
    shares = phase_shares(df)
    models = sorted(df["model"].unique())
    model_select = pn.widgets.Select(
        name="Model", options=models, value=models[0], width=240
    )

    detail_cache: dict[tuple[str, str], hv.Bars] = {}

    def cached_detail(model, algorithm):
        key = (model, algorithm)
        if key not in detail_cache:
            detail_cache[key] = detail_chart(shares, model, algorithm)
        return detail_cache[key]

    @pn.depends(model_select)
    def view(model):
        order = (
            totals[totals["model"] == model]
            .sort_values("seconds", ascending=False)["algorithm"]
            .tolist()
        )
        default = order[0] if order else None
        present = {family_of(a) for a in order}
        legend = family_legend([f for f in FAMILY_ORDER if f in present])
        overview = overview_bar(totals, model)
        tap = hv.streams.Tap(source=overview, x=default)

        def detail(x, y):
            algorithm = x if x in set(order) else default
            return cached_detail(model, algorithm)

        detail_view = hv.DynamicMap(detail, streams=[tap])
        return pn.Column(
            legend,
            pn.pane.HoloViews(overview, sizing_mode="stretch_width"),
            pn.pane.Markdown(
                "Clique numa barra para ver a composicao de fases do algoritmo."
            ),
            pn.pane.HoloViews(detail_view, sizing_mode="stretch_width"),
        )

    return pn.Column(
        pn.pane.Markdown("# EnerFL - Client stage times"),
        pn.Row(model_select),
        pn.panel(view),
        sizing_mode="stretch_width",
        margin=(5, 20),
    )


ROOT = os.environ.get("ENERFL_RESULTS", "previous_results")
build_app(ROOT).servable()
