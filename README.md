# enerfl-dashboard

Panel dashboard for exploring and comparing [EnerFL](https://github.com/tsilvaaraujo/enerfl) federated-learning energy profiles.

It reads the `metrics_*.csv` run artifacts produced by the benchmarking harness and the EnerFL analysis layer, and renders them as interactive charts. The first view is the client-side stage-time composition.

## Install

```bash
python -m venv .venv
. .venv/Scripts/activate        # on Windows; use .venv/bin/activate on Linux/macOS
pip install -e .
```

`enerfl` is declared as a git dependency. For local development against a checkout, install it editable instead:

```bash
pip install -e ../enerfl
pip install -e . --no-deps
pip install panel hvplot holoviews pandas
```

## Run

Point `ENERFL_RESULTS` at a directory that contains `metrics_*.csv` runs (searched recursively) and serve the app.

PowerShell:

```powershell
$env:ENERFL_RESULTS = "C:\path\to\results"
panel serve src\enerfl_dashboard\app.py --show
```

bash:

```bash
ENERFL_RESULTS=/path/to/results panel serve src/enerfl_dashboard/app.py --show
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```
