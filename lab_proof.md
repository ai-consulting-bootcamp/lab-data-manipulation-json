# Lab Proof — Data Manipulation + JSON Handling (Titanic)

## 1. Lab goal and artifact changed
**Goal:** load the Titanic passenger data, compute descriptive statistics, find missing values, engineer features that separate survivors from non-survivors, and export everything to JSON through Python classes.

**Files:**
| File | What it is |
|---|---|
| [`titanic_analysis.ipynb`](titanic_analysis.ipynb) | The full notebook, Steps 1–7, with a markdown explanation and saved outputs for each step |
| [`data/titanic.csv`](data/titanic.csv) | Input: Kaggle `train.csv`, renamed |
| [`data/titanic_data.json`](data/titanic_data.json) | Output: statistics, missing values, feature analysis and 891 passenger records |
| [`run_output.txt`](run_output.txt) | Plain-text copy of every cell output from the run |
| [`failure_demo.txt`](failure_demo.txt) | Reproduction of the failure described in section 4 |

### Rubric map: where each item is proven
| # | Rubric item | Evidence |
|---|---|---|
| 1, 8, 14 | Download/import CSV · Step 1 setup | `data/titanic.csv` (Kaggle `train.csv`); Step 1 cell of the notebook |
| 15 | Step 2 explore | Shape, columns, dtypes and `head()` in `run_output.txt` |
| 2, 9, 16 | Mean / median / std · Step 3 | Statistics table in section 2 |
| 3, 10, 17 | Missing values · Step 4 | Missing-values table in section 2 |
| 4, 11, 18 | ≥2 engineered features · Step 5 | FamilySize, IsAlone, AgeGroup, plus bonus Title, FarePerPerson, Deck |
| 5 | Survived vs. not survived | Feature comparison and survival rates in section 2 |
| 6, 12, 19 | JSON export with classes · Step 6 | `Passenger` and `TitanicDataset` classes; `TitanicDataset.to_json()` writes `data/titanic_data.json` |
| 7, 13, 20 | Validate JSON · Step 7 | `validate_json()` reloads the file and runs 6 checks → `JSON VALIDATION PASSED` (section 3) |

## 2. Run and evidence
**Run:** opened `titanic_analysis.ipynb` and clicked **Run All**
**Input:** `data/titanic.csv`, which has 891 rows and 12 columns.

**Descriptive statistics** (NaN values skipped):

| Column | Mean | Median | Std |
|---|---|---|---|
| Age | 29.70 | 28.00 | 14.53 |
| Fare | 32.20 | 14.45 | 49.69 |
| SibSp | 0.52 | 0.00 | 1.10 |
| Parch | 0.38 | 0.00 | 0.81 |
| Pclass | 2.31 | 3.00 | 0.84 |
| Survived | 0.38 | 0.00 | 0.49 |

The checkpoint expected Age ≈ 29–30 and Fare ≈ 32. Both match. Fare's mean is more than double its median, so the distribution is heavily right-skewed. A few very expensive tickets pull the mean up.

**Missing values:**

| Column | Missing | % |
|---|---|---|
| Cabin | 687 | 77.10 |
| Age | 177 | 19.87 |
| Embarked | 2 | 0.22 |

These match the expected values (≈177 / ≈20% for Age, ≈77% for Cabin, ≈0.2% for Embarked).

**Engineered features: survived vs. not survived**

| Feature | Survived | Not survived | Reading |
|---|---|---|---|
| FamilySize (mean) | 1.94 | 1.88 | Almost no difference as a mean |
| IsAlone (share) | 0.48 | 0.68 | Passengers travelling alone died more often |
| FarePerPerson (mean) | 29.97 | 13.65 | Strong signal; stands in for wealth and class |

Survival rate by group:
- **IsAlone:** passengers with family survived at 50.6%, passengers alone at 30.4%.
- **AgeGroup:** Child 54.0%, Adult 41.8%, Senior 36.5%, Young Adult 35.1%, Unknown 29.4%.
- **Title** (bonus feature): Mrs 79.4%, Miss 70.3%, Master 57.5%, Mr 15.7%. Title combines sex and age, which makes it the strongest feature here.
- **Deck** (bonus feature): passengers with a known deck survived at 46.7–75.8%, while those with Unknown survived at 30.0%. A missing Cabin value is a signal in itself, because it mostly means 3rd class.

**Insight:** FamilySize shows almost nothing as a mean, yet IsAlone splits survival clearly. The same raw data can look useless or useful depending on how the feature is built.

## 3. Final output
`data/titanic_data.json` is about 384 KB. Its top-level keys are:
```
metadata · statistics · missing_values · feature_analysis · passengers
```
The validation step reloads the file and checks the following:
- it parses as JSON
- all five top-level keys are present
- it has 891 passenger records
- every numeric column has mean, median and std
- the Age missing count equals 177
- each passenger record contains FamilySize, IsAlone and AgeGroup

Console result: `JSON VALIDATION PASSED`.

Example record:
```json
{"PassengerId": 1, "Survived": 0, "Pclass": 3, "Name": "Braund, Mr. Owen Harris",
 "Sex": "male", "Age": 22.0, "Cabin": null, "FamilySize": 2, "IsAlone": 0,
 "AgeGroup": "Young Adult", "Title": "Mr", "FarePerPerson": 3.62, "Deck": "Unknown"}
```

## 4. Failure / limitation
**Failure:** exporting raw pandas values to JSON breaks in two ways (see `failure_demo.txt`):
1. `json.dumps(row['Survived'])` → `TypeError: Object of type int64 is not JSON serializable`.
2. A missing value (`NaN`) does not raise an error. Python writes `NaN` into the file, but `NaN` is **not valid JSON**, so other systems such as JavaScript or strict parsers would reject the file.

**Fix:** the `to_native()` helper converts numpy types to `int`/`float`/`bool` and turns `NaN` into `null` before export.

**Limitation:** the 177 missing ages are kept as `Unknown`, not imputed. That group has the lowest survival rate (29.4%), so filling them with the median would hide a real pattern. A model would still need a deliberate decision on how to handle them.

## 5. Reusable rule for the next lab
Before exporting to JSON, convert every value to a native Python type and map NaN to `null`. Then reload the file and validate it, because a successful `json.dump` does not prove the JSON is valid.
