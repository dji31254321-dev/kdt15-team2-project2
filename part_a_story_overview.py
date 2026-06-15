import pandas as pd

from project_utils import find_file, read_nasa_csv


raw_path = find_file("raw*.csv")
td_path = find_file("TD_*.csv")

raw = read_nasa_csv(raw_path)
td = read_nasa_csv(td_path)
td_default = td[pd.to_numeric(td["default_flag"], errors="coerce") == 1]

print("[PPT 1-5] Project overview numbers")
print(f"Raw file: {raw_path.name}")
print(f"TD file: {td_path.name}")
print(f"Raw rows/cols: {raw.shape}")
print(f"TD rows/cols: {td.shape}")
print(f"TD default rows: {td_default.shape[0]}")
print(f"Joinable planets: {raw['pl_name'].isin(td_default['pl_name']).sum()}")

print("\nDiscovery year range")
print(raw["disc_year"].describe())

print("\nTop discovery methods")
print(raw["discoverymethod"].value_counts().head(8))

print("\nColumns to introduce in PPT")
columns = [
    "pl_name",
    "hostname",
    "disc_year",
    "discoverymethod",
    "pl_rade",
    "pl_bmasse",
    "pl_eqt",
    "sy_dist",
    "pl_trandep",
    "pl_trandur",
]
print(columns)

