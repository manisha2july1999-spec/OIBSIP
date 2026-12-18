# Task 1: Iris Flower Classification

## Objective
Train a machine learning model that classifies iris flowers into **setosa**, **versicolor** or **virginica** from 4 measurements: sepal length, sepal width, petal length and petal width (in cm).

## Demo
Demo video: [ManishaSingh_Task1_Demo.mp4](demo/ManishaSingh_Task1_Demo.mp4) (2-3 min walkthrough, 1080p)

## Dataset
- **Source:** the [UCI Iris dataset](https://archive.ics.uci.edu/dataset/53/iris), loaded with scikit-learn's built-in [`load_iris()`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html). No download is needed, so the `data/` folder is empty.
- **Size:** 150 flowers, 4 numeric features, 1 target column (`species`).
- **Classes:** 50 flowers of each species (perfectly balanced).
- **Missing values:** none.

## Steps
1. **Load data:** `load_iris()` converted to a pandas DataFrame with a `species` column.
2. **EDA:** shape, data types, null value check, `describe()`, class counts.
3. **Visualisation:** pairplot coloured by species and box plots of each feature.
4. **Feature selection:** a correlation heatmap (features + species code) shows that **petal length (0.95)** and **petal width (0.96)** are the most discriminative features. Random Forest feature importance confirms this (~87% combined).
5. **Train/test split:** 80/20 with `stratify=y` and `random_state=42` (120 train, 30 test).
6. **Models:** Logistic Regression, K-Nearest Neighbors (k=5), Decision Tree, Random Forest (100 trees). Logistic Regression and KNN use `StandardScaler`.
7. **Evaluation:** accuracy, confusion matrix heatmap and classification report for each model.
8. **Comparison:** test accuracy plus **5-fold cross-validation**. The test set has only 30 flowers, so one mistake changes accuracy by 3.33%, and test accuracy alone can be misleading.
9. **Prediction:** the best model predicts the species of a new flower.

## Results

| Model | Test Accuracy | 5-Fold CV Mean | CV Std Dev |
|---|---|---|---|
| **Random Forest** | 90.00% | **96.67%** | **0.021** |
| Logistic Regression | 93.33% | 96.00% | 0.039 |
| KNN | 93.33% | 96.00% | 0.025 |
| Decision Tree | 93.33% | 95.33% | 0.034 |

All models classify **setosa** perfectly. The few mistakes are between **versicolor** and **virginica**, which overlap slightly.

## Best Model: Random Forest
- It has the **highest 5-fold CV accuracy (96.67%)** and the **lowest standard deviation**, so it is the most accurate and the most consistent across different data splits.
- Its lower test score (90% vs 93.33%) is a difference of **just one flower** out of 30, which is normal random variation on such a small test set.
- Logistic Regression (96.0% CV) is a very close second and the simplest model.

**Sample prediction:** a new flower with sepal 6.3 × 2.9 cm and petal 5.6 × 1.8 cm is predicted as **virginica**.

## How to run
From the repository root:
```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
cd DataScience-Task1-IrisClassification
jupyter notebook ManishaSingh_Task1.ipynb
```
Then choose **Kernel → Restart & Run All**. All charts are saved in the [`images/`](./images/) folder.

## Screenshots

**Pairplot by species**
![Pairplot](images/pairplot.png)

**Box plots of each feature**
![Box plots](images/boxplots.png)

**Correlation heatmap**
![Correlation heatmap](images/correlation_heatmap.png)

**Confusion matrices**

| Logistic Regression | KNN |
|---|---|
| ![LR](images/confusion_matrix_logistic_regression.png) | ![KNN](images/confusion_matrix_knn.png) |

| Decision Tree | Random Forest |
|---|---|
| ![DT](images/confusion_matrix_decision_tree.png) | ![RF](images/confusion_matrix_random_forest.png) |

**Random Forest feature importance**
![Feature importance](images/feature_importance.png)

**Model comparison**
![Model comparison](images/model_comparison.png)
