import pandas as pd
import numpy as np

df = pd.read_csv('durag picks/data/2025/processed/features.csv')

# Only rows where we have actual results and metrics
df = df[df['actual_margin'].notna() & df['metrics_available']].copy()

cols = [
    'actual_margin',
    'talent_diff',
    'ppa_off_diff',
    'ppa_def_diff',
    'pt_diff_diff',
    'win_prob_home',
    'talent_x_alpha',
    'metrics_x_1malpha',
]

# Correlation with actual_margin
print("=== Correlation with actual_margin ===")
print(df[cols].corr()['actual_margin'].round(3).to_string())

# Correlation matrix to spot collinearity
print("\n=== Full correlation matrix ===")
print(df[cols].corr().round(3).to_string())

# Check what's inside metrics_x_1malpha vs ppa_off_diff
print("\n=== metrics_x_1malpha decomposition check ===")
print(f"corr(ppa_off_diff, metrics_x_1malpha):  {df['ppa_off_diff'].corr(df['metrics_x_1malpha']):.3f}")
print(f"corr(ppa_def_diff, metrics_x_1malpha):  {df['ppa_def_diff'].corr(df['metrics_x_1malpha']):.3f}")
print(f"corr(pt_diff_diff, metrics_x_1malpha):  {df['pt_diff_diff'].corr(df['metrics_x_1malpha']):.3f}")
print(f"corr(win_prob_home, ppa_off_diff):       {df['win_prob_home'].corr(df['ppa_off_diff']):.3f}")
print(f"corr(win_prob_home, metrics_x_1malpha):  {df['win_prob_home'].corr(df['metrics_x_1malpha']):.3f}")