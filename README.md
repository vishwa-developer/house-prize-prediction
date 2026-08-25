# House Price Prediction

This project explores a house-price dataset and builds regression models to estimate `price` from property characteristics and location information.

## Project contents

- `house_price_prediction.ipynb` — exploratory data analysis, preprocessing, model training, evaluation, and hyperparameter tuning.
- `modified_data.csv` — the dataset expected by the notebook after download.
- `requirements.txt` — Python dependencies.

## Dataset

The notebook downloads the dataset through KaggleHub using the dataset identifier `debayank2024/house-price-prediction`. It then loads `modified_data.csv`.

The recorded dataset contains 4,600 rows and 18 columns:

`date`, `price`, `bedrooms`, `bathrooms`, `sqft_living`, `sqft_lot`, `floors`, `waterfront`, `view`, `condition`, `sqft_above`, `sqft_basement`, `yr_built`, `yr_renovated`, `street`, `city`, `statezip`, and `price_per_sqft`.

The notebook output reports no missing values and no duplicate rows.

## Workflow

1. Load the data with pandas.
2. Inspect shape, data types, descriptive statistics, missing values, and duplicates.
3. Examine distributions and potential outliers using histograms, box plots, and the IQR method.
4. Analyze categorical and date columns.
5. Calculate correlations and visualize feature relationships.
6. Split the data into training and test sets with an 80/20 split and `random_state=42`.
7. Standardize numerical features and one-hot encode `city` and `statezip` using a scikit-learn pipeline.
8. Train and compare Linear Regression, Ridge, Lasso, and Gradient Boosting models.
9. Tune Ridge, Lasso, and Gradient Boosting hyperparameters with five-fold cross-validation.

The prediction features used by the final modeling section are:

- Numerical: `bedrooms`, `bathrooms`, `sqft_living`, `sqft_lot`, `floors`, `waterfront`, `view`, `condition`, `yr_built`, `yr_renovated`
- Categorical: `city`, `statezip`

`price` is the target. `street`, `date`, and `price_per_sqft` are analyzed but are not used as final model features.

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\\Scripts\\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the requirements:

```bash
pip install -r requirements.txt
```

Open and run `house_price_prediction.ipynb` in Jupyter or Google Colab. If you run it outside Kaggle, update the CSV path in the data-loading cell to the location where `modified_data.csv` was downloaded.

## Recorded results

The notebook records the following test-set results from its comparison section:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 158,678.13 | 983,125.72 | 0.0523 |
| Ridge | 158,293.43 | 983,150.70 | 0.0522 |
| Lasso | 168,584.58 | 985,966.52 | 0.0468 |
| Gradient Boosting | 160,081.20 | 982,845.66 | 0.0528 |

The tuned Ridge pipeline’s five-fold cross-validation output reports a mean R² of approximately `0.6967`, a mean MAE of approximately `112,516.11`, and a mean RMSE of approximately `206,797.08`. These values are reported exactly as saved in the notebook; rerunning the notebook may produce different results if the dataset or environment changes.

## Limitations

- The notebook is exploratory and does not save a trained model or provide a prediction API.
- The raw `price` column contains zero-valued records in the saved output, which may materially affect regression metrics.
- The notebook identifies potential outliers but does not consistently remove or transform them before modeling.
- Test-set performance is low in the recorded comparison, so the models should not be used for production pricing decisions without additional validation and data-quality work.

## License

No license is specified in the notebook. Add an appropriate license before redistributing the project or dataset.
