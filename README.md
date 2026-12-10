# Yes Bank Stock Price Prediction – Data Science Project

A complete, reproducible Python project for exploring Yes Bank historical stock data and building a machine-learning model to estimate the next trading day's closing price.

> **Important:** The real Yes Bank CSV dataset was not included with the uploaded materials. This project does not invent real observations or claim model scores. Add the official/course-provided CSV to `data/yes_bank_stock.csv` before running the real analysis. A clearly labelled synthetic demo mode is available only to test the software workflow.

## Project workflow
1. Load and validate historical OHLC data.
2. Clean dates, numeric columns, duplicates and missing values.
3. Explore closing prices, trading range, returns, volatility and correlations.
4. Create chronological lag/rolling-window features (no random train/test split).
5. Train and compare a baseline, Linear Regression, Random Forest and Gradient Boosting models.
6. Evaluate using MAE, RMSE and R² on a chronological holdout set.
7. Save the best model, metrics, predictions and plots.
8. Run a small Streamlit prediction interface.

## Expected dataset
Place the course-provided CSV at `data/yes_bank_stock.csv`. The file should contain:
- `Date`
- `Open`
- `High`
- `Low`
- `Close`

Column names are matched case-insensitively. Extra columns such as `Volume` are ignored. The project predicts the next trading day's `Close` using information available through the current day. It is an educational exercise, not investment advice.

## Setup (Windows 11)
```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the project
### 1. Add dataset
Copy your actual CSV to `data\yes_bank_stock.csv`.

### 2. Run analysis and model training
```bat
python src\train.py
```
Optional dataset path:
```bat
python src\train.py --data "C:\path\to\your\yes_bank.csv"
```

### 3. Open the notebook
```bat
jupyter notebook
```
Open `notebooks/Yes_Bank_Data_Science_Project.ipynb` and run all cells from top to bottom.

### 4. Launch the app after training
```bat
streamlit run app.py
```

## Output files
- `outputs/eda_summary.txt`
- `outputs/model_metrics.csv`
- `outputs/test_predictions.csv`
- `outputs/figures/` – EDA and model evaluation plots
- `models/best_model.joblib`
- `models/model_metadata.json`

## Optional software-only demo
To verify the pipeline without a course dataset:
```bat
python src\train.py --make-demo-data
```
This creates synthetic data for testing only. Do **not** submit demo results as findings about actual Yes Bank stock.

## Suggested submission checklist
- [ ] Replace demo/missing data with the official course dataset.
- [ ] Run every notebook cell and check outputs.
- [ ] Review the metrics and explain limitations honestly.
- [ ] Add your own name, course details and screenshots to the presentation/report.
- [ ] Submit the notebook, trained model, figures, report and presentation as required by the portal.

## Limitations
Historical OHLC prices alone cannot capture news, market-wide events, liquidity or all corporate actions. A next-day price estimate is uncertain and should not be used to make trading decisions. Chronological evaluation reduces leakage but does not guarantee future performance.
