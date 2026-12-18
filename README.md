# OIBSIP – Oasis Infobyte Data Science Internship

This repository contains my work for the **Oasis Infobyte Summer Internship Program (OIBSIP)**, Data Science domain.

## Tasks

| # | Task | Description | Folder |
|---|------|-------------|--------|
| 1 | Iris Flower Classification | Classify iris flowers into setosa, versicolor and virginica from sepal and petal measurements. | [DataScience-Task1-IrisClassification](./DataScience-Task1-IrisClassification/) |
| 3 | Car Price Prediction | Predict the selling price of a car from features such as brand, year, mileage and fuel type. | [DataScience-Task3-CarPricePrediction](./DataScience-Task3-CarPricePrediction/) |
| 4 | Email Spam Detection | Classify emails as spam or ham (not spam) using NLP and machine learning. | [DataScience-Task4-EmailSpamDetection](./DataScience-Task4-EmailSpamDetection/) |

## Folder structure

```
OIBSIP/
├── README.md
├── requirements.txt
├── .gitignore
├── DataScience-Task1-IrisClassification/
│   ├── ManishaSingh_Task1.ipynb
│   ├── data/        # empty: Iris is built into scikit-learn
│   ├── demo/        # ManishaSingh_Task1_Demo.mp4
│   ├── images/      # saved charts
│   └── README.md
├── DataScience-Task3-CarPricePrediction/
│   ├── ManishaSingh_Task3.ipynb
│   ├── data/        # car data.csv
│   ├── demo/        # ManishaSingh_Task3_Demo.mp4
│   ├── images/
│   └── README.md
└── DataScience-Task4-EmailSpamDetection/
    ├── ManishaSingh_Task4.ipynb
    ├── data/        # spam.csv
    ├── demo/        # ManishaSingh_Task4_Demo.mp4
    ├── images/
    └── README.md
```

Each task README has the objective, dataset link, steps, results, how to run, screenshots and a link to the demo video.

## Setup

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
jupyter notebook
```

## Tech stack

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, NLTK, WordCloud, Jupyter

## Author

**Manisha Singh**, Data Science Intern at Oasis Infobyte
