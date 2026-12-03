import pandas as pd

INPUT_FILE = "complete_data.csv"
OUTPUT_FILE = "complete_data_normalized.csv"

# Column positions in INPUT_FILE, counting from 1
MINMAX_COLUMNS = [4, 7, 22, 23]
BINARY_COLUMNS = [2, 3, 5, 24]
ORDINAL_COLUMNS = {6: {"Eco": 0, "Eco Plus": 1, "Business": 2}}
MISSING = ["", "NA", "N/A", "NaN", "nan", "null"]  # accepted in numeric columns

# Read everything as text so that untouched columns are not reformatted
data = pd.read_csv(INPUT_FILE, dtype=str, keep_default_na=False)

needed = max(MINMAX_COLUMNS + BINARY_COLUMNS + list(ORDINAL_COLUMNS))
if data.shape[1] < needed:
    raise ValueError(f"{INPUT_FILE} has only {data.shape[1]} columns, expected at least {needed}")

print("Min-max scaling:")
for position in MINMAX_COLUMNS:
    name = data.columns[position - 1]
    text = data[name].str.strip()
    values = pd.to_numeric(text.mask(text.isin(MISSING)), errors="raise").astype(float)
    low, high = values.min(), values.max()
    if high == low:
        scaled = values * 0  # constant column becomes 0
    else:
        scaled = (values - low) / (high - low)
    data[name] = scaled  # missing values stay empty
    print(f"  column {position} ({name}): min={low}, max={high}, missing={values.isna().sum()}")

print("Binary conversion:")
for position in BINARY_COLUMNS:
    name = data.columns[position - 1]
    text = data[name].str.strip()
    categories = sorted(text[text != ""].unique())
    if len(categories) != 2:
        raise ValueError(f"Column {position} ({name}) has {len(categories)} distinct values, "
                         f"expected 2: {categories[:10]}")
    mapping = {categories[0]: 0, categories[1]: 1}
    data[name] = text.map(mapping).astype("Int64")  # empty cells stay empty
    print(f"  column {position} ({name}): {mapping}, missing={(text == '').sum()}")

print("Ordinal conversion:")
for position, mapping in ORDINAL_COLUMNS.items():
    name = data.columns[position - 1]
    text = data[name].str.strip()
    unknown = sorted(set(text[text != ""]) - set(mapping))
    if unknown:
        raise ValueError(f"Column {position} ({name}) has unexpected values: {unknown[:10]}")
    data[name] = text.map(mapping).astype("Int64")  # empty cells stay empty
    print(f"  column {position} ({name}): {mapping}, missing={(text == '').sum()}")

data.to_csv(OUTPUT_FILE, index=False)
print(f"Wrote {OUTPUT_FILE}: {len(data)} rows, {data.shape[1]} columns")
