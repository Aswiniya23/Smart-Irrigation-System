import pandas as pd

files = [
    ("results/time_based_rf_lstm_comparison.csv", None),
    ("results/time_based_lr_ann_comparison.csv", None)
]

frames = []

for file, _ in files:
    df = pd.read_csv(file)
    frames.append(df)

final = pd.concat(frames, ignore_index=True)

final.to_csv(
    "results/final_four_model_comparison.csv",
    index=False
)

print("\nFINAL FOUR MODEL COMPARISON")
print(final.to_string(index=False))

print("\nSaved successfully!")