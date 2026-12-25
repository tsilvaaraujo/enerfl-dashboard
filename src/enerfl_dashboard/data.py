from pathlib import Path

import pandas as pd

from enerfl.analysis.run_comparison import parse_run_name
from enerfl.analysis.server_metrics import ServerMetrics

CLIENT_STAGE_COLUMNS = (
    ("local_training_time_train", "local_training", "train"),
    ("data_loading_time_train", "data_loading", "train"),
    ("model_creation_time_train", "model_creation", "train"),
    ("model_deserialization_time_train", "model_deserialization", "train"),
    ("model_serialization_time_train", "model_serialization", "train"),
    ("local_evaluation_time_evaluate", "local_evaluation", "evaluate"),
    ("data_loading_time_evaluate", "data_loading", "evaluate"),
    ("model_creation_time_evaluate", "model_creation", "evaluate"),
    ("model_deserialization_time_evaluate", "model_deserialization", "evaluate"),
)

STAGE_COLUMNS = (
    "dataset",
    "model",
    "algorithm",
    "clients",
    "job_id",
    "round",
    "phase",
    "stage",
    "seconds",
)

STAGE_CATEGORY = {
    "local_training": "compute",
    "local_evaluation": "compute",
    "data_loading": "data_loading",
    "model_creation": "model_creation",
    "model_deserialization": "model_io",
    "model_serialization": "model_io",
}

ALGORITHM_FAMILY = {
    "FedAvg": "baseline",
    "FedAdam": "server-side",
    "FedMedian": "server-side",
    "Krum": "server-side",
    "Bulyan": "server-side",
    "FedExP": "server-side",
    "FedProx": "client-side",
    "FedDyn": "client-side",
    "FedSAM": "client-side",
    "MOON": "client-side",
    "SCAFFOLD": "communication",
    "TopK": "communication",
}

UNKNOWN_FAMILY = "other"

FAMILY_ORDER = (
    "baseline",
    "server-side",
    "client-side",
    "communication",
    UNKNOWN_FAMILY,
)


def family_of(algorithm: str) -> str:
    """Family of an algorithm, or 'other' when it is not classified yet.

    Add a new aggregation algorithm by giving it an entry in ALGORITHM_FAMILY.
    Until then it renders under 'other' so it stays visible as unclassified."""
    return ALGORITHM_FAMILY.get(algorithm, UNKNOWN_FAMILY)


def load_stage_times(root: str | Path) -> pd.DataFrame:
    """Return a tidy frame of client-side stage times per run and round.

    Each row is one client stage's wall-clock time within one round of one run,
    tagged with its phase (train or evaluate). The client stages are measured in
    the client process and are nested inside the server's send/receive window, so
    they compose the client's work rather than the full round wall time.
    """
    records: list[dict] = []
    for metrics_csv in sorted(Path(root).rglob("metrics_*.csv")):
        meta = parse_run_name(metrics_csv.stem)
        if not meta:
            continue
        server = ServerMetrics.from_csv(str(metrics_csv))
        for column, stage, phase in CLIENT_STAGE_COLUMNS:
            for round_index, seconds in server.round_series(column).items():
                records.append(
                    {
                        "dataset": meta["dataset"],
                        "model": meta["model"],
                        "algorithm": meta["algorithm"],
                        "clients": meta["clients"],
                        "job_id": meta["job_id"],
                        "round": round_index,
                        "phase": phase,
                        "stage": stage,
                        "seconds": seconds,
                    }
                )
    return pd.DataFrame(records, columns=list(STAGE_COLUMNS))


def algorithm_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Per model and algorithm: total client seconds summed over rounds and
    phases, for the overview bar."""
    return df.groupby(["model", "algorithm"], as_index=False)["seconds"].sum()


def phase_shares(df: pd.DataFrame) -> pd.DataFrame:
    """Per model, algorithm, phase and stage: seconds summed over rounds and the
    share (percent) of that run's total client-side time."""
    totals = df.groupby(
        ["model", "algorithm", "phase", "stage"], as_index=False
    )["seconds"].sum()
    client_total = totals.groupby(["model", "algorithm"])["seconds"].transform(
        "sum"
    )
    totals["pct"] = totals["seconds"] / client_total * 100
    return totals
