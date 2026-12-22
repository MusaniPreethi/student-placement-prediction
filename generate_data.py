"""Creates a practice dataset (synthetic, NOT real student records)."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1000

df = pd.DataFrame({
    "cgpa": rng.normal(7.2, 0.9, n).clip(5, 10).round(2),
    "internships": rng.integers(0, 4, n),
    "projects": rng.integers(0, 6, n),
    "aptitude_score": rng.normal(65, 15, n).clip(20, 100).round(),
    "communication_score": rng.integers(1, 11, n),
    "backlogs": rng.choice([0, 1, 2, 3], n, p=[0.7, 0.17, 0.09, 0.04]),
})

# Rule used to decide placement, plus random noise like real life
score = (1.3 * (df.cgpa - 7.2) + 0.7 * (df.internships - 1.5)
         + 0.35 * (df.projects - 2.5) + 0.05 * (df.aptitude_score - 65)
         + 0.25 * (df.communication_score - 5.5) - 0.9 * df.backlogs + 0.5)
df["placed"] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)

# Leave some values empty so there is something to clean
for col in ["cgpa", "aptitude_score"]:
    df.loc[rng.choice(n, 30, replace=False), col] = np.nan

df.to_csv("students.csv", index=False)
print("Saved students.csv")
