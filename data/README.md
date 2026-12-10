# Data

The dataset is **not** included in this repository (the files are 1.5–80 MB each and
are distributed by their original authors).

## Source

*Affective Language Forecasting* — Matero & Schwartz. Download it from the authors'
release and place the file here:

```
data/raw/daily_all_labels.csv
```

## Expected columns

| Column      | Type  | Description                               |
|-------------|-------|-------------------------------------------|
| `user_id`   | int   | Anonymised user identifier                |
| `day_id`    | int   | Day index (sorted ascending per user)     |
| `affect`    | float | Daily affect (valence) score              |
| `intensity` | float | Daily emotional intensity score           |

Rows with missing values are dropped. Users with fewer than
`min_days_per_user` (default 8) days are skipped.

`data/processed/` is reserved for any cached intermediate files and is gitignored.
