import pandas as pd
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
#sys.path.insert(0, str(ROOT / "gmm"))

DATA = ROOT / "complete_data_normalized.csv"







INPUT_FILE = ROOT / "complete_data_normalized.csv"
SEED = 69  # change for a different random split

# Column positions in INPUT_FILE, counting from 1
OMIT = [1, 7, 22, 23, 24]

data = pd.read_csv(INPUT_FILE)

if data.shape[1] < max(OMIT):
    raise ValueError(f"{INPUT_FILE} has only {data.shape[1]} columns, expected at least {max(OMIT)}")

omitted = [data.columns[i - 1] for i in OMIT]
print(f"Omitting columns: {omitted}")
data = data.drop(columns=omitted)

shuffled = data.sample(frac=1, random_state=SEED).reset_index(drop=True)

n = len(shuffled)
n_train = round(n * 0.7)
n_validate = round(n * 0.2)

splits = {
    "gmm_train.csv": shuffled.iloc[:n_train],
    "gmm_validate.csv": shuffled.iloc[n_train:n_train + n_validate],
    "gmm_test.csv": shuffled.iloc[n_train + n_validate:],  # remainder, about 10%
}

for filename, df in splits.items():
    df.to_csv(filename, index=False)
    print(f"{filename}: {len(df)} rows ({len(df) / max(n, 1):.1%})")
