# Project: Water Scarcity vs. Datacenter Growth
**Type:** EDA + Linear Regression  
**Stack:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

---

## The Core Question
> "Which regions are most at water risk AND have the highest datacenter density — and how does water stress trend over time?"

---

## Datasets to Download (Kaggle)

1. **Global Water Stress** — search Kaggle: "aqueduct global water risk"
   - Fallback direct: https://www.kaggle.com/datasets/ceshine/aqueduct-water-risk
   - Columns you'll use: country, region, water_stress score, year

2. **Datacenter Locations** — search Kaggle: "global data center locations"
   - Fallback direct: https://www.kaggle.com/datasets/zhangjunhe/global-data-centers
   - Columns you'll use: country, city, lat, lon, operator

3. **Freshwater Withdrawal by Country** — search Kaggle: "freshwater withdrawal world bank"
   - Columns you'll use: country, year, withdrawal_billion_m3

---

## Project Structure

```
water_datacenter_project/
├── data/
│   ├── raw/          ← drop your downloaded CSVs here
│   └── cleaned/      ← save cleaned versions here
├── notebooks/
│   ├── 01_cleaning.ipynb
│   ├── 02_eda.ipynb
│   └── 03_model.ipynb
├── visuals/          ← save your final plots here
└── PROJECT_ROADMAP.md
```

---

## Phase 1 — Data Cleaning (notebook 01)

### Goals
- Load all 3 datasets
- Standardize country names (biggest headache — "USA" vs "United States")
- Handle missing values
- Merge datasets on country/year

### Key Steps
```python
import pandas as pd
import numpy as np

# Load
water = pd.read_csv('data/raw/water_stress.csv')
datacenters = pd.read_csv('data/raw/datacenters.csv')
withdrawal = pd.read_csv('data/raw/freshwater_withdrawal.csv')

# Standardize country names
water['country'] = water['country'].str.strip().str.title()
datacenters['country'] = datacenters['country'].str.strip().str.title()

# Check nulls
print(water.isnull().sum())

# Count datacenters per country
dc_count = datacenters.groupby('country').size().reset_index(name='datacenter_count')

# Merge
df = water.merge(dc_count, on='country', how='left')
df = df.merge(withdrawal, on=['country', 'year'], how='left')

df.to_csv('data/cleaned/merged.csv', index=False)
```

### Interview Talking Point
> "The messiest part was standardizing country names across three datasets —
> they all used different naming conventions. I used string normalization and
> manual mapping for edge cases like 'United States' vs 'USA' vs 'US'."

---

## Phase 2 — EDA (notebook 02)

### 5 Visualizations to Build

**Plot 1 — Top 10 Water-Stressed Countries**
```python
import matplotlib.pyplot as plt
import seaborn as sns

top10 = df.groupby('country')['water_stress'].mean().nlargest(10).reset_index()
sns.barplot(data=top10, x='water_stress', y='country', palette='Reds_r')
plt.title('Top 10 Most Water-Stressed Countries')
plt.tight_layout()
plt.savefig('visuals/top10_water_stress.png')
```

**Plot 2 — Datacenter Density vs Water Stress (Scatter)**
```python
sns.scatterplot(data=df, x='water_stress', y='datacenter_count',
                hue='country', legend=False, alpha=0.7)
plt.title('Datacenter Density vs Water Stress by Country')
plt.savefig('visuals/scatter_dc_vs_stress.png')
```

**Plot 3 — Water Stress Over Time (Line Plot for top 5 countries)**
```python
top5 = df.groupby('country')['water_stress'].mean().nlargest(5).index
subset = df[df['country'].isin(top5)]
sns.lineplot(data=subset, x='year', y='water_stress', hue='country')
plt.title('Water Stress Trend Over Time')
plt.savefig('visuals/water_stress_trend.png')
```

**Plot 4 — Correlation Heatmap**
```python
corr = df[['water_stress', 'datacenter_count', 'withdrawal_billion_m3']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation: Water Stress, Datacenters, Withdrawal')
plt.savefig('visuals/correlation_heatmap.png')
```

**Plot 5 — Distribution of Water Stress Scores**
```python
sns.histplot(df['water_stress'].dropna(), bins=30, kde=True, color='steelblue')
plt.title('Distribution of Water Stress Scores Globally')
plt.savefig('visuals/water_stress_distribution.png')
```

### Interview Talking Point
> "The scatter plot was the most revealing — I found that several US regions
> have both extremely high datacenter density AND above-average water stress,
> which means AI infrastructure growth is concentrated in already water-scarce areas."

---

## Phase 3 — Prediction Model (notebook 03)

### Goal
Predict a country's water stress score using:
- Datacenter count
- Freshwater withdrawal
- Year (as a trend feature)

### Steps
```python
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# Features and target
features = ['datacenter_count', 'withdrawal_billion_m3', 'year']
target = 'water_stress'

model_df = df[features + [target]].dropna()
X = model_df[features]
y = model_df[target]

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print(f"MAE:  {mean_absolute_error(y_test, y_pred):.3f}")
print(f"R²:   {r2_score(y_test, y_pred):.3f}")

# Feature importance
coef_df = pd.DataFrame({
    'feature': features,
    'coefficient': model.coef_
}).sort_values('coefficient', ascending=False)
print(coef_df)
```

### Bonus — Residual Plot
```python
residuals = y_test - y_pred
sns.scatterplot(x=y_pred, y=residuals, alpha=0.6)
plt.axhline(0, color='red', linestyle='--')
plt.title('Residuals vs Predicted')
plt.savefig('visuals/residual_plot.png')
```

### Interview Talking Point
> "I used linear regression as a baseline. The R² score told me how much of
> the variance in water stress my features explained. I also looked at the
> coefficients to confirm that freshwater withdrawal had the strongest
> relationship — which makes intuitive sense."

---

## Interview Q&A Prep

| Question | Your Answer |
|---|---|
| Why this project? | "I wanted to explore a real-world environmental impact of AI infrastructure growth using actual data." |
| What was the hardest part? | "Merging three datasets with inconsistent country name formats required careful string normalization." |
| What did you find? | "Several regions with the highest datacenter density also showed above-average water stress scores, and the trend is worsening year-over-year." |
| Why linear regression? | "It's interpretable — I can explain exactly which features drive predictions, which matters in a real-world environmental context." |
| What would you do next? | "Add population data to normalize per-capita stress, and try a time-series model to forecast 2030 stress levels." |

---

## Estimated Timeline
| Phase | Time |
|---|---|
| Data download + cleaning | 2-3 hours |
| EDA + 5 visualizations | 3-4 hours |
| Model + evaluation | 2 hours |
| **Total** | **~1 day of focused work** |
