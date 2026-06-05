# Water Scarcity vs. Datacenter Growth

Exploring whether the global expansion of AI infrastructure is accelerating water stress in already at-risk regions.

## Core Question
> Which regions are most at water risk AND have the highest datacenter density — and how does that trend over time?

## Project Structure
```
├── data/
│   ├── raw/          ← original downloaded CSVs (gitignored)
│   └── cleaned/      ← processed data (gitignored)
├── notebooks/
│   ├── 01_cleaning.ipynb
│   ├── 02_eda.ipynb
│   └── 03_model.ipynb
├── visuals/          ← saved plots
├── requirements.txt
└── README.md
```

## Datasets
| Dataset | Source |
|---|---|
| Global Water Stress | [WRI Aqueduct via Kaggle](https://www.kaggle.com/) |
| Datacenter Locations | [Kaggle: Global Data Centers](https://www.kaggle.com/) |
| Freshwater Withdrawal | [World Bank via Kaggle](https://www.kaggle.com/) |

## Key Findings
_To be filled in after analysis._

## Tech Stack
Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn

## Setup
```bash
pip install -r requirements.txt
jupyter notebook
```

## Model
Linear regression predicting water stress score by country using datacenter density, freshwater withdrawal, and year as features.
