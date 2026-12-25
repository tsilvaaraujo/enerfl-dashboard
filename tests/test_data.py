from enerfl_dashboard.data import family_of, load_stage_times, phase_shares


def test_family_of_classifies_known_and_unknown_algorithms():
    assert family_of("Bulyan") == "server-side"
    assert family_of("MOON") == "client-side"
    assert family_of("SCAFFOLD") == "communication"
    assert family_of("TopK") == "communication"
    assert family_of("FedAvg") == "baseline"
    assert family_of("SomeNewAggregator") == "other"

HEADER = (
    "round,local_training_time_train,data_loading_time_train,"
    "model_creation_time_train,model_deserialization_time_train,"
    "model_serialization_time_train,local_evaluation_time_evaluate,"
    "data_loading_time_evaluate,model_creation_time_evaluate,"
    "model_deserialization_time_evaluate"
)


def _write_run(root, name, rows):
    lines = [HEADER]
    for row in rows:
        lines.append(",".join(str(value) for value in row))
    (root / f"{name}.csv").write_text("\n".join(lines) + "\n")


def test_load_stage_times_is_tidy_per_phase_stage_and_round(tmp_path):
    _write_run(
        tmp_path,
        "metrics_CIFAR-10_FedAvg_EfficientNet-B0_c3_rmx1r1_p1_6204582",
        [
            (1, 10.0, 0.8, 0.9, 0.03, 0.02, 2.0, 0.5, 0.4, 0.01),
            (2, 12.0, 0.1, 0.0, 0.03, 0.02, 2.5, 0.1, 0.0, 0.01),
        ],
    )

    df = load_stage_times(tmp_path)

    assert len(df) == 18
    assert set(df["phase"]) == {"train", "evaluate"}
    assert "local_evaluation" in set(df["stage"])
    assert list(df.columns) == [
        "dataset",
        "model",
        "algorithm",
        "clients",
        "job_id",
        "round",
        "phase",
        "stage",
        "seconds",
    ]
    first = df.iloc[0]
    assert first["dataset"] == "CIFAR-10"
    assert first["algorithm"] == "FedAvg"
    assert first["model"] == "EfficientNet-B0"
    assert first["clients"] == 3

    eval_r1 = df[
        (df["phase"] == "evaluate")
        & (df["stage"] == "local_evaluation")
        & (df["round"] == 1)
    ]
    assert eval_r1["seconds"].iloc[0] == 2.0


def test_phase_shares_sum_to_100_and_sum_seconds_over_rounds(tmp_path):
    _write_run(
        tmp_path,
        "metrics_CIFAR-10_FedAvg_EfficientNet-B0_c3_rmx1r1_p1_6204582",
        [
            (1, 10.0, 0.8, 0.9, 0.03, 0.02, 2.0, 0.5, 0.4, 0.01),
            (2, 12.0, 0.1, 0.0, 0.03, 0.02, 2.5, 0.1, 0.0, 0.01),
        ],
    )

    shares = phase_shares(load_stage_times(tmp_path))

    per_run = shares.groupby(["model", "algorithm"])["pct"].sum()
    assert abs(per_run.iloc[0] - 100.0) < 1e-6

    training = shares[
        (shares["phase"] == "train") & (shares["stage"] == "local_training")
    ]
    assert abs(training["seconds"].iloc[0] - 22.0) < 1e-6


def test_load_stage_times_skips_unparseable_metrics_files(tmp_path):
    _write_run(
        tmp_path, "metrics_bad", [(1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)]
    )
    assert load_stage_times(tmp_path).empty
