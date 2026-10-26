# Insurance Charges: Data Exploration and Feature Preparation

A Python project exploring the bundled insurance dataset and preparing features related to medical insurance charges. The current scripts calculate correlations and categorical association tests, transform selected columns, and print feature correlations.

> Despite the repository name, the current code does not train or evaluate a prediction model. This README describes the analysis that is present.

## Current workflow

- Loads `insurance.csv` with pandas and inspects numeric correlations.
- Removes duplicate rows and encodes sex, smoking status, and region.
- Creates BMI category indicators and standardizes age, BMI, and number of children.
- Calculates Pearson correlations with charges for selected features.
- Uses chi-square tests against binned charge values for selected categorical features.
- Builds a reduced feature table in `project.py`.

## Project files

- `insurance.csv` — input dataset.
- `project.py` — analysis and feature-preparation script.
- `insurance.py` — an alternate script with similar preprocessing and a correlation heatmap.

## Run locally

Install Python 3 and the packages used by the scripts:

```bash
python -m pip install numpy pandas matplotlib seaborn scipy scikit-learn
```

Run from the repository directory:

```bash
python project.py
```

## Next step for a prediction project

To support the repository's prediction name, add a train/test split, a documented regression model, evaluation metrics such as MAE and RMSE, and a comparison against a baseline. Fit preprocessing steps on training data only.
