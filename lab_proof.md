# Lab Proof

## 1. Goal and Changed Artifacts
- **Goal:** Load the Titanic dataset, compute summary stats and missing values, engineer survival features, export via Python classes to JSON, and validate the output.
- **Artifacts:** [`titanic_analysis.py`](./titanic_analysis.py), [`data/titanic.csv`](./data/titanic.csv), [`data/titanic_data.json`](./data/titanic_data.json).

## 2. Run and Evidence
- **Command:** `.venv/bin/python3 titanic_analysis.py`
- **Input:** `data/titanic.csv` (891 rows, 12 columns).
- **Evidence:**
  - Descriptive stats: `Age` mean `29.70` (`std 14.53`), `Fare` mean `32.20` (`std 49.69`).
  - Missing values: `Cabin` `687` (`77.10%`), `Age` `177` (`19.87%`), `Embarked` `2` (`0.22%`).
  - Engineered features: `IsAlone=0` survival rate `0.5056` vs `IsAlone=1` `0.3035`; `Child` (`Age < 18`) survival rate `0.5398` vs `Senior` `0.3649`.

## 3. Final Output
- Exported [`data/titanic_data.json`](./data/titanic_data.json) using `Passenger` and `TitanicDataset`.
- Validation passed: top-level keys (`metadata`, `missing_values`, `passengers`, `summary_statistics`), `891` passenger records, and `total_passengers: 891`, `survival_rate: 0.3838`.

## 4. Limitation
- System Python lacked `pandas`/`numpy`, requiring a local `.venv`; also `177` missing `Age` values fall into `AgeGroup="Unknown"` instead of being imputed.

## 5. Reusable Rule
- Convert NumPy/pandas scalars (`int()`, `float()`, `pd.notna()`) at the class boundary before calling `json.dump()` so serialization never fails on `NaN` or `int64`.
