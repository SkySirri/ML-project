import pandas as pd

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# Omit the first column from both files
train = train.iloc[:, 1:]
test = test.iloc[:, 1:]

# Mismatched columns would otherwise be silently filled with NaN
if set(train.columns) != set(test.columns):
    diff = set(train.columns) ^ set(test.columns)
    raise ValueError(f"Column mismatch between train.csv and test.csv: {diff}")

combined = pd.concat([train, test], ignore_index=True)
combined.to_csv("combined.csv", index=False)

print(f"combined.csv: {len(combined)} rows, {len(combined.columns)} columns")
