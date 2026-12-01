"""Titanic Data Analysis and JSON Export."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Step 1: Setting Up the Project
print("\n" + "=" * 50)
print("STEP 1: PROJECT SETUP")
print("=" * 50)

DATA_DIR = Path("data")
CSV_FILE = DATA_DIR / "titanic.csv"
JSON_FILE = DATA_DIR / "titanic_data.json"

DATA_DIR.mkdir(exist_ok=True)
print(f"Data directory: {DATA_DIR}")
print(f"CSV file location: {CSV_FILE}")
print(f"JSON file location: {JSON_FILE}")

# Step 2: Importing and Exploring the Data
print("\n" + "=" * 50)
print("STEP 2: IMPORTING AND EXPLORING DATA")
print("=" * 50)

if not CSV_FILE.exists():
    raise FileNotFoundError(f"Missing dataset at {CSV_FILE}")

df = pd.read_csv(CSV_FILE)
print(f"Dataset loaded successfully! Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("\nData types:")
print(df.dtypes)
print("\nFirst 5 rows:")
print(df.head())

# Step 3: Calculating Descriptive Statistics
print("\n" + "=" * 50)
print("STEP 3: DESCRIPTIVE STATISTICS")
print("=" * 50)

numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_stats = {}

for col in numeric_columns:
    stats = {
        "mean": round(float(df[col].mean(skipna=True)), 4),
        "median": round(float(df[col].median(skipna=True)), 4),
        "std": round(float(df[col].std(skipna=True)), 4),
    }
    numeric_stats[col] = stats
    print(
        f"{col:<12} | mean: {stats['mean']:>8.2f} | "
        f"median: {stats['median']:>8.2f} | std: {stats['std']:>8.2f}"
    )

# Step 4: Identifying Missing Values
print("\n" + "=" * 50)
print("STEP 4: MISSING VALUES ANALYSIS")
print("=" * 50)

missing_data = {}
for col in df.columns:
    missing_count = int(df[col].isna().sum())
    missing_percent = round(float((missing_count / len(df)) * 100), 2)
    missing_data[col] = {
        "count": missing_count,
        "percentage": missing_percent,
    }
    if missing_count > 0:
        print(f"{col:<12} | missing: {missing_count:>3} ({missing_percent:.2f}%)")

most_missing = max(missing_data.items(), key=lambda item: item[1]["count"])
print(f"Column with most missing values: {most_missing[0]} ({most_missing[1]['count']})")

# Step 5: Feature Engineering
print("\n" + "=" * 50)
print("STEP 5: FEATURE ENGINEERING")
print("=" * 50)

df_features = df.copy()
df_features["FamilySize"] = df_features["SibSp"] + df_features["Parch"] + 1
df_features["IsAlone"] = (df_features["FamilySize"] == 1).astype(int)


def categorize_age(age):
    """Categorize age into standard demographic groups."""
    if pd.isna(age):
        return "Unknown"
    if age < 18:
        return "Child"
    if age < 30:
        return "Young Adult"
    if age < 50:
        return "Adult"
    return "Senior"


df_features["AgeGroup"] = df_features["Age"].apply(categorize_age)
df_features["Title"] = df_features["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)

print("Sample engineered features:")
print(df_features[["SibSp", "Parch", "FamilySize", "IsAlone", "Age", "AgeGroup", "Title"]].head(10))

print("\nFEATURE ANALYSIS: SURVIVED vs NOT SURVIVED")
survived = df_features[df_features["Survived"] == 1]
not_survived = df_features[df_features["Survived"] == 0]

print("\nFamilySize by Survival:")
print(df_features.groupby("Survived")["FamilySize"].agg(["mean", "median", "std"]))
print(f"  Survived mean:     {survived['FamilySize'].mean():.2f}")
print(f"  Not Survived mean: {not_survived['FamilySize'].mean():.2f}")
print(f"  Difference:        {abs(survived['FamilySize'].mean() - not_survived['FamilySize'].mean()):.2f}")

print("\nSurvival Rate by IsAlone:")
print(df_features.groupby("IsAlone")["Survived"].agg(["count", "mean"]))

print("\nSurvival Rate by AgeGroup:")
print(df_features.groupby("AgeGroup")["Survived"].agg(["count", "mean"]))


# Step 6: Creating Data Export Classes
print("\n" + "=" * 50)
print("STEP 6: CREATING CLASSES AND EXPORTING JSON")
print("=" * 50)


class Passenger:
    """Represents a passenger record ready for JSON serialization."""

    def __init__(
        self,
        passenger_id,
        name,
        age,
        sex,
        survived,
        pclass,
        fare,
        embarked=None,
        family_size=None,
        is_alone=None,
        age_group=None,
        title=None,
    ):
        self.passenger_id = int(passenger_id) if pd.notna(passenger_id) else None
        self.name = str(name) if pd.notna(name) else None
        self.age = round(float(age), 2) if pd.notna(age) else None
        self.sex = str(sex) if pd.notna(sex) else None
        self.survived = int(survived) if pd.notna(survived) else None
        self.pclass = int(pclass) if pd.notna(pclass) else None
        self.fare = round(float(fare), 4) if pd.notna(fare) else None
        self.embarked = str(embarked) if pd.notna(embarked) else None
        self.family_size = int(family_size) if pd.notna(family_size) else None
        self.is_alone = bool(int(is_alone)) if pd.notna(is_alone) else None
        self.age_group = str(age_group) if pd.notna(age_group) else None
        self.title = str(title) if pd.notna(title) else None

    def to_dict(self):
        """Convert passenger attributes to a JSON-serializable dictionary."""
        return {
            "passenger_id": self.passenger_id,
            "name": self.name,
            "age": self.age,
            "sex": self.sex,
            "survived": self.survived,
            "pclass": self.pclass,
            "fare": self.fare,
            "embarked": self.embarked,
            "family_size": self.family_size,
            "is_alone": self.is_alone,
            "age_group": self.age_group,
            "title": self.title,
        }


class TitanicDataset:
    """Encapsulates the Titanic DataFrame, summary stats, and JSON export."""

    def __init__(self, dataframe, missing_summary=None, descriptive_stats=None):
        self.dataframe = dataframe
        self.missing_summary = missing_summary or {}
        self.descriptive_stats = descriptive_stats or {}
        self.passengers = []
        self._create_passengers()

    def _create_passengers(self):
        """Create Passenger objects from dataframe rows."""
        for idx, row in self.dataframe.iterrows():
            passenger = Passenger(
                passenger_id=row.get("PassengerId", idx),
                name=row.get("Name"),
                age=row.get("Age"),
                sex=row.get("Sex"),
                survived=row.get("Survived"),
                pclass=row.get("Pclass"),
                fare=row.get("Fare"),
                embarked=row.get("Embarked"),
                family_size=row.get("FamilySize"),
                is_alone=row.get("IsAlone"),
                age_group=row.get("AgeGroup"),
                title=row.get("Title"),
            )
            self.passengers.append(passenger)

    def get_summary_stats(self):
        """Calculate and return high-level dataset statistics."""
        total = len(self.passengers)
        survived_count = sum(1 for p in self.passengers if p.survived == 1)
        not_survived_count = sum(1 for p in self.passengers if p.survived == 0)
        ages = [p.age for p in self.passengers if p.age is not None]
        fares = [p.fare for p in self.passengers if p.fare is not None]

        return {
            "total_passengers": total,
            "survived": survived_count,
            "did_not_survive": not_survived_count,
            "survival_rate": round(survived_count / total, 4) if total else 0.0,
            "average_age": round(sum(ages) / len(ages), 2) if ages else None,
            "average_fare": round(sum(fares) / len(fares), 2) if fares else None,
        }

    def to_json(self, filename=JSON_FILE):
        """Export dataset metadata, statistics, missing values, and passengers to JSON."""
        summary = self.get_summary_stats()
        data = {
            "metadata": {
                "dataset_name": "Titanic Passenger Dataset",
                "export_date": datetime.now().isoformat(),
                "total_passengers": summary["total_passengers"],
                "survival_rate": summary["survival_rate"],
            },
            "summary_statistics": {
                "overall": summary,
                "numeric_columns": self.descriptive_stats,
            },
            "missing_values": self.missing_summary,
            "passengers": [p.to_dict() for p in self.passengers],
        }

        output_path = Path(filename)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        print(f"Data exported to {output_path} ({len(self.passengers)} passengers)")
        return data


dataset = TitanicDataset(
    df_features,
    missing_summary=missing_data,
    descriptive_stats=numeric_stats,
)
summary_stats = dataset.get_summary_stats()
print("Dataset summary statistics:")
for key, value in summary_stats.items():
    print(f"  {key}: {value}")

dataset.to_json(JSON_FILE)

# Step 7: Testing and Validation
print("\n" + "=" * 50)
print("STEP 7: TESTING AND VALIDATION")
print("=" * 50)

with JSON_FILE.open("r", encoding="utf-8") as f:
    json_data = json.load(f)

required_top_keys = {"metadata", "summary_statistics", "missing_values", "passengers"}
missing_top_keys = required_top_keys - set(json_data.keys())
assert not missing_top_keys, f"Missing top-level keys: {missing_top_keys}"

assert len(json_data["passengers"]) == len(df), (
    f"Expected {len(df)} passengers, got {len(json_data['passengers'])}"
)
assert json_data["metadata"]["total_passengers"] == len(df), "Metadata passenger count mismatch"

required_passenger_keys = {
    "passenger_id",
    "name",
    "age",
    "sex",
    "survived",
    "pclass",
    "fare",
    "embarked",
    "family_size",
    "is_alone",
    "age_group",
    "title",
}
sample_passenger = json_data["passengers"][0]
missing_passenger_keys = required_passenger_keys - set(sample_passenger.keys())
assert not missing_passenger_keys, f"Missing passenger keys: {missing_passenger_keys}"

assert json_data["missing_values"]["Age"]["count"] == int(df["Age"].isna().sum())
assert "Age" in json_data["summary_statistics"]["numeric_columns"]

print(f"JSON loaded successfully from {JSON_FILE}")
print(f"Top-level keys verified: {sorted(json_data.keys())}")
print(f"Passenger records verified: {len(json_data['passengers'])}")
print("Sample passenger record:")
print(json.dumps(sample_passenger, indent=2))
print("\nAll validation checks passed!")
