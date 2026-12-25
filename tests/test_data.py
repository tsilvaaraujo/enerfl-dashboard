from enerfl_dashboard.data import load_stage_times

HEADER = (
    "round,local_training_time_train,data_loading_time_train,"
    "model_creation_time_train,model_deserialization_time_train,"
    "model_serialization_time_train"
)


def _write_run(root, name, rows):
    lines = [HEADER]
    for row in rows:
        lines.append(",".join(str(value) for value in row))
    (root / f"{name}.csv").write_text("\n".join(lines) + "\n")


def test_load_stage_times_is_tidy_per_stage_and_round(tmp_path):
    _write_run(
        tmp_path,
        "metrics_CIFAR-10_FedAvg_EfficientNet-B0_c3_rmx1r1_p1_6204582",
        [
            (1, 10.0, 0.8, 0.9, 0.03, 0.02),
            (2, 12.0, 0.1, 0.0, 0.03, 0.02),
        ],
    )

    df = load_stage_times(tmp_path)

    assert len(df) == 10  # 5 stages x 2 rounds
    assert set(df["stage"]) == {
        "local_training",
        "data_loading",
        "model_creation",
        "model_deserialization",
        "model_serialization",
    }
    assert list(df.columns) == [
        "dataset",
        "model",
        "algorithm",
        "clients",
        "job_id",
        "round",
        "stage",
        "seconds",
    ]
    first = df.iloc[0]
    assert first["dataset"] == "CIFAR-10"
    assert first["algorithm"] == "FedAvg"
    assert first["model"] == "EfficientNet-B0"
    assert first["clients"] == 3

    training_r2 = df[(df["stage"] == "local_training") & (df["round"] == 2)]
    assert training_r2["seconds"].iloc[0] == 12.0


def test_load_stage_times_skips_unparseable_metrics_files(tmp_path):
    _write_run(tmp_path, "metrics_bad", [(1, 1.0, 1.0, 1.0, 1.0, 1.0)])
    assert load_stage_times(tmp_path).empty
