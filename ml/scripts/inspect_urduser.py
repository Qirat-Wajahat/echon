import pandas as pd
import os

METADATA_PATH = "ml/data/urduser/UrduSER_Description.xlsx"
DATA_DIR = "ml/data/urduser"

# Real header row is the SECOND row in the sheet (row index 1), not the first
df = pd.read_excel(METADATA_PATH, header=1)

# Rename to clean English column names for use in code from here on
df.columns = [
    "transcript", "emotion", "gender", "actor",
    "actor_id", "sample_format", "sample_rate",
    "file_format", "duration_sec", "file_name", "serial_number"
]

# Clean stray whitespace in actor names (saw a duplicate like ' سجل علی' vs 'سجل علی')
df["actor"] = df["actor"].str.strip()

print("Total rows:", len(df))
print("\nUnique emotions:", df["emotion"].unique())
print("\nUnique actors (should be 10):", df["actor"].unique())
print("\nActor ID range:", df["actor_id"].min(), "-", df["actor_id"].max())
print("\nRows per emotion:")
print(df["emotion"].value_counts())
print("\nRows per actor:")
print(df["actor"].value_counts())

print("\nFirst 3 rows:")
print(df[["file_name", "emotion", "actor", "actor_id", "duration_sec"]].head(3))

# Save the cleaned metadata for the next script to use directly
df.to_csv("ml/data/urduser/metadata_clean.csv", index=False)
print("\nSaved cleaned metadata to ml/data/urduser/metadata_clean.csv")