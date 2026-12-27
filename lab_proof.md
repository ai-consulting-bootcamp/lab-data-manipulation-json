# Lab Proof – Data Manipulation + JSON Handling

**Student:** Isata Dionne Koroma  
**Programme:** AI Consulting & Integration  
**Week:** 1  
**Date:** 27 December 2026

## 1. Lab Goal and Artifacts

The objective of this lab was to explore and process the
Titanic passenger dataset using Python and Pandas, calculate
descriptive statistics, identify missing values, create new
features, and export structured data to JSON.

### Project Files

- [Python analysis script](titanic_analysis.py)
- [Original Titanic dataset – Kaggle](https://www.kaggle.com/competitions/titanic/data)
- Generated output: `titanic_output.json`

### Reproducing the Results

1. Download `train.csv` from Kaggle after accepting the dataset terms.
2. Create a `data` folder and save the dataset as `data/titanic.csv`.
3. Install pandas using `python -m pip install pandas`.
4. Run `python titanic_analysis.py` from the project directory.

The script generates and validates `titanic_output.json` containing 891 passenger records.

The original dataset and full JSON output are retained locally and excluded from the public repository to respect Kaggle's data redistribution restrictions.

## 2. Input, Execution and Evidence

The Titanic training dataset was downloaded from Kaggle
and saved as `data/titanic.csv`.

Execution command:

```bash
python titanic_analysis.py
```

The original dataset contains 891 passenger records
and 12 variables.

### Descriptive Statistics

| Variable |  Mean | Median | Standard Deviation |
| -------- | ----: | -----: | -----------------: |
| Age      | 29.70 |  28.00 |              14.53 |
| Fare     | 32.20 |  14.45 |              49.69 |
| SibSp    |  0.52 |   0.00 |               1.10 |
| Parch    |  0.38 |   0.00 |               0.81 |

### Missing Values

| Variable | Missing Count | Missing Percentage |
| -------- | ------------: | -----------------: |
| Age      |           177 |             19.87% |
| Cabin    |           687 |             77.10% |
| Embarked |             2 |              0.22% |

The remaining nine variables contain no missing values.

### Feature Engineering

Three new variables were created:

- FamilySize: Number of family members including the passenger.
- IsAlone: Indicates whether the passenger travelled alone.
- AgeGroup: Categorises passengers into age groups.

### Survival Analysis

| Age Group | Survival Rate |
| --------- | ------------: |
| Child     |         58.0% |
| Teenager  |         42.9% |
| Adult     |         38.9% |
| Senior    |         22.7% |

Passengers travelling with recorded family members had
an observed survival rate of 50.6%, compared with 30.4%
for passengers travelling alone according to FamilySize.

These findings describe associations rather than causal
relationships.

### Execution Evidence

```text
JSON export successful!
JSON validation passed!
Passenger records: 891
Required keys: ['total_passengers', 'statistics',
                'missing_values', 'passengers']
Content validation passed!
Failure test passed: Invalid JSON detected.
```

## 3. Final Output

The processed data was successfully exported to
[titanic_output.json](titanic_output.json).

The JSON file contains:

- 891 passenger records
- Descriptive statistics
- Missing value information
- Three engineered features

The output was reloaded and validated for structure,
record completeness and content consistency.

## 4. Failure Scenario and Limitations

An intentionally malformed JSON string was tested.
The program successfully detected the invalid JSON
using JSONDecodeError.

A practical issue encountered during development was
accidentally entering Python code into the zsh terminal.
This was resolved by cancelling the terminal input,
saving the Python script and executing it correctly.

The dataset also contains substantial missing cabin
information (77.10%) and missing age information (19.87%).

Missing ages were not artificially replaced. Therefore,
passengers without recorded ages were excluded from
the age-group survival comparison.

## 5. Reusable Rule for Future Labs

Inspect data quality before transforming data, and
validate the structure and content of the final output
before integrating it into another software system.

## 6. Learning Reflection

### Data Import

I learned how to download external CSV data, organise
it within a project and import it using Pandas.

### Statistical Analysis

I applied mean, median and standard deviation to
understand the central tendency and dispersion of data.
This connects with my previous academic experience
in Health Sciences.

### Missing Values

Identifying missing values is essential because
incomplete information can affect the reliability
of statistical analysis and AI predictions.

### Feature Engineering

Creating new variables helped reveal patterns that
were not immediately visible in the original dataset.

### Classes

Using Python classes helped organise related data
and functionality into reusable components.

### JSON Export

JSON provides a structured format for exchanging
information between applications, APIs and data systems.

These skills are particularly relevant to my professional
development in Healthcare AI Consulting, where data
quality, interoperability and validation are essential.

## Conclusion

The seven core technical steps were completed
successfully, including JSON export, content validation
and a controlled failure test.
