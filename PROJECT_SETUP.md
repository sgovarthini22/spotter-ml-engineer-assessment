# Spotter Freight Rate ML Assessment

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run initial dataset inspection

Keep the supplied CSV files in `data/`, then run:

```powershell
python src/eda.py
```

The script writes `outputs/missing_values.csv` and `outputs/dataset_summary.csv`.

## Assessment deliverables

Follow the supplied assessment PDF and README. The required final prediction file must contain exactly:
`load_id,predicted_rate`

The December chart inputs must retain their original seven columns and be completed with positive `predicted_rate` values. Run the supplied scorer after producing both files:

```powershell
python score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
```

Do not commit `.venv/` or private credentials to GitHub.
