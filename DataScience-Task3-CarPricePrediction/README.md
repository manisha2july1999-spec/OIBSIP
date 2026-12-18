# Task 3: Car Price Prediction

## Objective
Build a regression model that predicts the **selling price of a used car** from its details: showroom price, age, kilometres driven, fuel type, seller type, transmission, number of previous owners and brand.

## Demo
Demo video: [ManishaSingh_Task3_Demo.mp4](demo/ManishaSingh_Task3_Demo.mp4) (2-3 min walkthrough, 1080p)

## Dataset
- **Source:** [Vehicle dataset from CarDekho on Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho), file `car data.csv`, saved in [`data/`](./data/).
- **Size:** 301 rows, 9 columns (299 after removing duplicates). It includes both cars and two-wheelers.
- **Columns:** `Car_Name`, `Year`, `Selling_Price`, `Present_Price`, `Kms_Driven`, `Fuel_Type`, `Seller_Type`, `Transmission`, `Owner`.
- **Prices** are in lakh rupees. `Present_Price` is the current showroom price of the same model.

## Steps
1. **Load data** and print the column names, so the code uses the real names (`Kms_Driven`, `Seller_Type`).
2. **Data cleaning:** null check (none), removed **2 duplicate rows**, standardised text (stripped spaces and consistent case; fixed 10 car names with extra spaces).
3. **Feature engineering:**
   - `Car_Age = current year - Year`
   - `Brand` = first word of `Car_Name`. For cars, the first word is the *model* (e.g. `city`, `corolla`), so a small dictionary maps models to their real brand (city → Honda, corolla → Toyota).
   - Dropped `Year` and `Car_Name`.
4. **EDA:** price distribution (histogram + KDE), price vs fuel type, price vs car age, price vs transmission.
5. **Encoding:** brands with fewer than 10 vehicles are grouped into `Other`, then `pd.get_dummies(drop_first=True)`.
6. **Correlation heatmap** of numeric features.
7. **Train/test split:** 80/20, `random_state=42` (239 train, 60 test).
8. **Models:** Linear Regression, Random Forest Regressor, Gradient Boosting Regressor.
9. **Evaluation:** MAE, RMSE, R² on the test set, plus 5-fold cross-validation R², because the 60-car test set is small.
10. **Best model:** actual vs predicted plot and feature importance chart.
11. **`predict_price(...)`** function to predict the price of a new car.

## Results

| Model | MAE (lakh) | RMSE (lakh) | Test R² | 5-Fold CV R² |
|---|---|---|---|---|
| Linear Regression | 1.498 | **2.534** | **0.751** | 0.841 |
| Random Forest | 1.408 | 3.443 | 0.540 | 0.859 |
| **Gradient Boosting** | **1.177** | 2.735 | 0.710 | **0.891** |

### Best model: Gradient Boosting Regressor
- **Lowest MAE:** a typical prediction is off by about **1.18 lakh**.
- **Highest 5-fold CV R² (0.89):** the most reliable score, because it tests on all 299 vehicles instead of one 60-car split.
- Linear Regression has a higher *test* R² because it makes smaller mistakes on 3 unusual old Toyotas in this particular test set. It is the weakest model in cross-validation.

**Example:** a 2015 Honda City (showroom 9.5 lakh, 40,000 km, petrol, dealer, manual, first owner) is predicted to sell for **6.78 lakh**. Similar Honda Citys in the data sold for 6.70 to 7.50 lakh.

## Key insights
- **Present_Price is the strongest predictor** (correlation 0.88 with selling price, ~90% of feature importance). **Car_Age** is second (~8%).
- **Diesel** (median 7.6 lakh) and **automatic** (median 5.75 lakh) vehicles sell for more than petrol (2.65 lakh) and manual (3.25 lakh), partly because they tend to be bigger, more expensive cars.
- Selling prices are **right-skewed**: most vehicles sell for under 10 lakh. The large group under 1 lakh is mostly two-wheelers.
- The biggest errors come from **unusual cars**: old luxury cars that sold very cheaply (a 20-year-old Camry sold for 2.5 lakh) and the most expensive cars (a 33 lakh Fortuner). More data for these cases would improve the model.

## How to run
From the repository root:
```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
cd DataScience-Task3-CarPricePrediction
jupyter notebook ManishaSingh_Task3.ipynb
```
Then choose **Kernel → Restart & Run All**. All charts are saved in the [`images/`](./images/) folder.

## Screenshots

**Selling price distribution**
![Price distribution](images/price_distribution.png)

| Price vs fuel type | Price vs transmission |
|---|---|
| ![Fuel type](images/price_vs_fuel_type.png) | ![Transmission](images/price_vs_transmission.png) |

**Price vs car age**
![Car age](images/price_vs_car_age.png)

**Correlation heatmap**
![Correlation heatmap](images/correlation_heatmap.png)

| Actual vs predicted (Gradient Boosting) | Feature importance (Gradient Boosting) |
|---|---|
| ![Actual vs predicted](images/actual_vs_predicted.png) | ![Feature importance](images/feature_importance.png) |
