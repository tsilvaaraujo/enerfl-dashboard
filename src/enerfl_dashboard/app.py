import os

import holoviews as hv
import hvplot.pandas  # noqa: F401  (registers the .hvplot accessor)
import pandas as pd
import panel as pn

from .data import load_stage_times

pn.extension(sizing_mode="stretch_width")
hv.extension("bokeh")

# Fixed stage order and the validated categorical palette (data-viz slots 1-5).
# The dominant stage (local_training) takes the highest-contrast slot.
STAGE_ORDER = (
    "local_training",
    "data_loading",
    "model_creation",
    "model_deserialization",
    "model_serialization",
)
STAGE_COLORS = {
    "local_training": "#257de0",
    "data_loading": "#f47230",
    "model_creation": "#00b894",
    "model_deserialization": "#f2a600",
    "model_serialization": "#ee7fac",
}


def stage_composition_chart(df: pd.DataFrame, model: str) -> hv.Bars:
    """Stacked bar of client-side stage time per algorithm for one model."""
    subset = df[df["model"] == model]
    totals = (
        subset.groupby(["algorithm", "stage"], as_index=False)["seconds"].sum()
    )
    totals["stage"] = pd.Categorical(
        totals["stage"], categories=STAGE_ORDER, ordered=True
    )
    totals = totals.sort_values(["algorithm", "stage"])
    return totals.hvplot.bar(
        x="algorithm",
        y="seconds",
        by="stage",
        stacked=True,
        cmap=STAGE_COLORS,
        legend="top",
        rot=45,
        height=460,
        responsive=True,
        xlabel="algorithm",
        ylabel="seconds (sum over rounds)",
        title=f"Client-side stage composition - {model}",
    )


def build_app(root: str) -> pn.template.FastListTemplate:
    df = load_stage_times(root)
    if df.empty:
        message = pn.pane.Alert(
            f"No metrics_*.csv runs found under {root!r}. "
            "Point ENERFL_RESULTS at a results directory.",
            alert_type="warning",
        )
        return pn.template.FastListTemplate(
            title="EnerFL Dashboard", main=[message]
        )

    models = sorted(df["model"].unique())
    algorithms = sorted(df["algorithm"].unique())
    model_select = pn.widgets.Select(
        name="Model", options=models, value=models[0]
    )
    algo_select = pn.widgets.MultiChoice(
        name="Algorithms", options=algorithms, value=algorithms
    )

    @pn.depends(model_select, algo_select)
    def plot(model, selected):
        chosen = selected or algorithms
        return stage_composition_chart(df[df["algorithm"].isin(chosen)], model)

    return pn.template.FastListTemplate(
        title="EnerFL Dashboard - Stage times",
        sidebar=[pn.pane.Markdown("## Filters"), model_select, algo_select],
        main=[pn.panel(plot)],
    )


ROOT = os.environ.get("ENERFL_RESULTS", "previous_results")
build_app(ROOT).servable()
