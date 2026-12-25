from pathlib import Path

import pandas as pd

from enerfl.analysis.run_comparison import parse_run_name
from enerfl.analysis.server_metrics import ServerMetrics

CLIENT_STAGE_COLUMNS = (
    ("local_training_time_train", "local_training"),
    ("data_loading_time_train", "data_loading"),
    ("model_creation_time_train", "model_creation"),
    ("model_deserialization_time_train", "model_deserialization"),
    ("model_serialization_time_train", "model_serialization"),
)

STAGE_COLUMNS = (
    "dataset",
    "model",
    "algorithm",
    "clients",
    "job_id",
    "round",
    "stage",
    "seconds",
)


def load_stage_times(root: str | Path) -> pd.DataFrame:
    """Return a tidy frame of client-side stage times per run and round.

    Each row is one client stage's wall-clock time within one training round of
    one run. The client stages are measured in the client process and are nested
    inside the server's send/receive window, so they compose the client's work
    (they sum to client_total_time) rather than the full round wall time.
    """
    records: list[dict] = []
    for metrics_csv in sorted(Path(root).rglob("metrics_*.csv")):
        meta = parse_run_name(metrics_csv.stem)
        if not meta:
            continue
        server = ServerMetrics.from_csv(str(metrics_csv))
        for column, stage in CLIENT_STAGE_COLUMNS:
            for round_index, seconds in server.round_series(column).items():
                records.append(
                    {
                        "dataset": meta["dataset"],
                        "model": meta["model"],
                        "algorithm": meta["algorithm"],
                        "clients": meta["clients"],
                        "job_id": meta["job_id"],
                        "round": round_index,
                        "stage": stage,
                        "seconds": seconds,
                    }
                )
    return pd.DataFrame(records, columns=list(STAGE_COLUMNS))
