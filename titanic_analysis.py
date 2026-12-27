# Step 1: Project Setup

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "titanic.csv"

print("Project directory:", BASE_DIR)
print("Dataset path:", DATA_PATH)
print("Dataset exists:", DATA_PATH.exists())

# Step 2: Importing and Exploring the Data

import pandas as pd

df = pd.read_csv(DATA_PATH)

print("\nFirst five passenger records:")
print(df.head())

print("\nDataset dimensions:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

# Step 3: Calculating Descriptive Statistics

numeric_columns = df.select_dtypes(include="number")

statistics = numeric_columns.agg(["mean", "median", "std"])

print("\nDescriptive statistics:")
print(statistics.round(2))

# Step 4: Identifying Missing Values

missing_values = df.isnull().sum()

missing_percentage = (missing_values / len(df)) * 100

missing_summary = pd.DataFrame({
    "Missing Count": missing_values,
    "Missing Percentage": missing_percentage.round(2)
})

print("\nMissing values analysis:")
print(missing_summary)

# Step 5: Feature Engineering

df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 12, 18, 60, float("inf")],
    labels=["Child", "Teenager", "Adult", "Senior"]
)

print("\nEngineered features:")
print(df[["FamilySize", "IsAlone", "AgeGroup"]].head())

# Comparing engineered features with survival

print("\nSurvival rate by family size:")
print(df.groupby("FamilySize")["Survived"].mean().round(3))

print("\nSurvival rate by travelling alone:")
print(df.groupby("IsAlone")["Survived"].mean().round(3))

print("\nSurvival rate by age group:")
print(df.groupby("AgeGroup", observed=True)["Survived"].mean().round(3))

# Step 6: Creating Data Export Classes

import json

class Passenger:
    def __init__(self, record):
        self.record = record

    def to_dict(self):
        return {
            key: None if pd.isna(value) else value
            for key, value in self.record.items()
        }

class TitanicDataset:
    def __init__(self, dataframe, statistics, missing_summary):
        self.dataframe = dataframe
        self.statistics = statistics
        self.missing_summary = missing_summary

    def export_to_json(self, output_path):
        passengers = [
            Passenger(record).to_dict()
            for record in self.dataframe.to_dict("records")
        ]

        output = {
            "total_passengers": len(self.dataframe),
            "statistics": self.statistics.to_dict(),
            "missing_values": self.missing_summary.to_dict(),
            "passengers": passengers
        }

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(output, file, indent=4, allow_nan=False)

        return output_path

    # Create the dataset object

dataset = TitanicDataset(df, statistics, missing_summary)

# Define the JSON output path

OUTPUT_PATH = BASE_DIR / "titanic_output.json"

# Export the processed data

dataset.export_to_json(OUTPUT_PATH)

print("\nJSON export successful!")
print("Output file:", OUTPUT_PATH)

# Step 7: Testing and Validation

with open(OUTPUT_PATH, "r", encoding="utf-8") as file:
    loaded_data = json.load(file)

required_keys = [
    "total_passengers",
    "statistics",
    "missing_values",
    "passengers"
]

assert all(key in loaded_data for key in required_keys)

assert loaded_data["total_passengers"] == len(df)

assert len(loaded_data["passengers"]) == len(df)

assert all(
    feature in passenger
    for passenger in loaded_data["passengers"]
    for feature in ["FamilySize", "IsAlone", "AgeGroup"]
)

print("\nJSON validation passed!")
print("Passenger records:", len(loaded_data["passengers"]))
print("Required keys:", list(loaded_data.keys()))

# Additional content validation

assert loaded_data["statistics"] == statistics.to_dict()

assert loaded_data["missing_values"] == missing_summary.to_dict()

assert all(
    passenger["FamilySize"] ==
    passenger["SibSp"] + passenger["Parch"] + 1
    for passenger in loaded_data["passengers"]
)

assert all(
    passenger["IsAlone"] == int(passenger["FamilySize"] == 1)
    for passenger in loaded_data["passengers"]
)

print("Content validation passed!")

# Failure scenario: Invalid JSON

invalid_json = '{"total_passengers": 891,'

try:
    json.loads(invalid_json)
except json.JSONDecodeError:
    print("Failure test passed: Invalid JSON detected.")
else:
    raise AssertionError("Invalid JSON was not detected.")