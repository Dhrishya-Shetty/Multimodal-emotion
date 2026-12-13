import numpy as np
import pandas as pd

y_pred = np.load(r"evaluation/results/y_pred.npy", allow_pickle=True)
y_true = np.load(r"evaluation/results/y_true.npy", allow_pickle=True)

print("y_pred:", y_pred.shape, y_pred.dtype)
print("y_true:", y_true.shape, y_true.dtype)
print("First 10 preds:", y_pred[:10])
print("First 10 true :", y_true[:10])

test = pd.read_csv(r"data/splits/test_split.csv")
print("\ntest_split shape:", test.shape)
print("test_split columns:", list(test.columns))
print(test.head())