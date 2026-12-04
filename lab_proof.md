# Lab Proof: Data Manipulation + JSON Handling (Titanic)

## 1. Goal and artifacts
**Goal:** load the Titanic passenger dataset, measure it (statistics and missing values), engineer new features that may predict survival, export everything to JSON with Python classes, and validate the JSON.

**Artifacts (in this folder):**
- [`titanic_analysis.ipynb`](titanic_analysis.ipynb): my notebook for all 7 steps, with a title and explanation above each cell.
- [`data/titanic.csv`](data/titanic.csv): input data (Titanic `train.csv`, 891 passengers, 12 columns), downloaded from the public datasciencedojo mirror of the Kaggle dataset.
- [`output/titanic_processed.json`](output/titanic_processed.json): the exported JSON (statistics, missing values, survival comparison and 891 passenger records).

## 2. Workflow
1. **Setup:** created `data/` and downloaded the CSV with `curl -L -o data/titanic.csv "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"`. The notebook checks `CSV exists: True`.
2. **Import and explore:** `pd.read_csv`, `df.shape`, `df.info()`, `df.head()`.
3. **Descriptive statistics:** mean, median and std for every numeric column (`select_dtypes(include="number")`).
4. **Missing values:** `df.isnull().sum()`, converted to percentages and sorted.
5. **Feature engineering:** `FamilySize`, `IsAlone` and `AgeGroup`, compared for survivors and non-survivors with `groupby`.
6. **Export class:** `Passenger` (one record, with `to_dict()`) and `TitanicDataset` (loads the data, engineers features, computes statistics, missing values and the survival comparison, and has `export_to_json(out_path)`, which returns the file path).
7. **Validation:** reload the JSON, assert the required keys, the passenger count and the Age missing count.

## 3. One run: input and evidence
**Input:** `data/titanic.csv`. `df.shape` gives `(891, 12)`.

**Descriptive statistics:**

| Column | Mean | Median | Std |
|---|---|---|---|
| Survived | 0.38 | 0.00 | 0.49 |
| Pclass | 2.31 | 3.00 | 0.84 |
| Age | 29.70 | 28.00 | 14.53 |
| SibSp | 0.52 | 0.00 | 1.10 |
| Parch | 0.38 | 0.00 | 0.81 |
| Fare | 32.20 | 14.45 | 49.69 |

Fare's mean (32.20) is more than double its median (14.45), so a few very expensive tickets skew the average; the median is the better "typical fare". The Survived mean of 0.38 means a 38% survival rate.

**Missing values:**

| Column | Count | Percent |
|---|---|---|
| Cabin | 687 | 77.10 |
| Age | 177 | 19.87 |
| Embarked | 2 | 0.22 |

**Engineered features, survivors (1) against non-survivors (0):**

| Survived | FamilySize (mean) | IsAlone (rate) |
|---|---|---|
| 0 | 1.88 | 0.68 |
| 1 | 1.94 | 0.48 |

| AgeGroup | Survival rate |
|---|---|
| Child (0-12) | 0.58 |
| Teen (12-18) | 0.43 |
| YoungAdult (18-35) | 0.38 |
| Adult (35-60) | 0.40 |
| Senior (60-100) | 0.23 |

**Insights:**
- `IsAlone` separates the groups best: 68% of non-survivors travelled alone, against 48% of survivors.
- `FamilySize` alone barely differs (1.88 against 1.94).
- Children had the highest survival rate (58%) and seniors the lowest (23%), which fits "women and children first".

## 4. Final output
`export_to_json` printed:
```
Saved to: output/titanic_processed.json
Passengers exported: 891
```
Validation output:
```
Top-level keys: ['dataset', 'total_passengers', 'statistics', 'missing_values', 'survival_comparison', 'passengers']
Passengers in file: 891
Age stats: {'mean': 29.7, 'median': 28.0, 'std': 14.53}
First passenger: {'id': 1, 'name': 'Braund, Mr. Owen Harris', 'sex': 'male', 'pclass': 3, 'survived': 0, 'age': 22.0, 'fare': 7.25, 'family_size': 2, 'is_alone': 0, 'age_group': 'YoungAdult'}
Validation passed
```

## 5. Failures and limitations
- **Copy-paste error:** the first `curl` failed with `zsh: unknown file attribute: h`. The chat had turned the URL into a Markdown link, so brackets were pasted into zsh. Fixed by putting the URL in quotes and copying it as plain text.
- **JSON serialization:** pandas and numpy values (`int64`, `float64`) and `NaN` can't be saved by `json.dump`. I converted every value with `int()`, `float()` or `str()`, and turned missing values into `None` (`null` in JSON).
- **Limitation:** 177 passengers have no age, so their `AgeGroup` is also empty (it shows up as 177 missing in the export). The age-group survival rates are based only on the 714 passengers with a known age. Cabin (77% missing) was not used for any feature.
- **Open question:** `IsAlone` also overlaps with sex and class (many lone travellers were third-class men), so it may not be the real cause. A next step would be to compare survival by `Sex` and `Pclass` together with `IsAlone`.

## 6. Reusable rule
Inspect before you transform (shape, types and missing counts first), and convert every value to a plain Python type before writing JSON.

## Reflection
- **Data import:** downloading the CSV to `data/` with `curl` and checking `CSV_PATH.exists()` makes the setup repeatable.
- **Statistics:** comparing mean and median shows skew (Fare). Std shows the spread (Age varies by about 14.5 years).
- **Missing data:** it tells you which columns you can trust. Cabin is too empty to use, and Age needs care.
- **Feature engineering:** `IsAlone` revealed a pattern that the raw `SibSp` and `Parch` columns hide.
- **Classes:** they keep the data and all the processing in one reusable object with clear methods, so the export is one call.
- **JSON:** it's a universal format that APIs, web apps and other languages can read directly.
