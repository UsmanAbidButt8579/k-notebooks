# Kaggle Notebooks: Data Science & Machine Learning

A growing collection of complete, end-to-end data science and machine learning notebooks, published on Kaggle. Each notebook walks through the full workflow: data inspection and cleaning, exploratory analysis, feature engineering, model comparison, tuning, error analysis and interpretation.

**Author:** Usman Abid Butt, Research Investigator at CMT - Clean Mobility & Thermofluids, Universitat Politècnica de València (UPV)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/usman-abid-b-85b961186/)
[![GitHub](https://img.shields.io/badge/GitHub-UsmanAbidButt8579-181717?logo=github&logoColor=white)](https://github.com/UsmanAbidButt8579)
[![X](https://img.shields.io/badge/X-@UsmanButt851329-000000?logo=x&logoColor=white)](https://x.com/UsmanButt851329)
[![Kaggle](https://img.shields.io/badge/Kaggle-usmanabidbutt8579-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/usmanabidbutt8579)

---

## Notebooks

| # | Notebook | Task | Dataset | Highlights |
|---|----------|------|---------|------------|
| 01 | [Breast Cancer Diagnosis with Machine Learning](notebooks/01_breast_cancer_diagnosis_ml.ipynb) | Binary classification | Breast Cancer Wisconsin (Diagnostic), built into scikit-learn | Stratified CV, hyperparameter tuning, ROC and PR curves, recall-first threshold chosen without touching the test set, permutation importance, calibration, learning curve |
| 02 | [Diamond Price Prediction: EDA & Machine Learning](notebooks/02_diamond_price_eda_ml.ipynb) | Regression | [Diamonds Prices](https://www.kaggle.com/datasets/usmanabidbutt8579/diamonds-prices) (about 54,000 diamonds) | Data cleaning, power-law price vs carat, confounding between the 4 Cs and carat, log-price modelling, tuned gradient boosting, error analysis by price band, partial dependence |

More notebooks are added regularly.

## Repository structure

```
kaggle-notebooks/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── diamonds/
│       └── diamonds.csv        # dataset used by notebook 02
└── notebooks/
    ├── 01_breast_cancer_diagnosis_ml.ipynb
    └── 02_diamond_price_eda_ml.ipynb
```

Notebook 01 uses a dataset that ships with scikit-learn, so it needs no data file.

## Run locally

```bash
git clone https://github.com/UsmanAbidButt8579/kaggle-notebooks.git
cd kaggle-notebooks

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter lab
```

Open any notebook in `notebooks/` and choose **Run All**. Notebook 02 finds `diamonds.csv` automatically in the `data/` folder.

## Run on Kaggle

Open the notebook on Kaggle and attach the dataset with **Add Input**. The file path is detected automatically under `/kaggle/input`.

## Tools used

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn.

## Data sources and credits

- **Breast Cancer Wisconsin (Diagnostic):** distributed with scikit-learn (originally from the UCI Machine Learning Repository).
- **Diamonds:** a commonly used dataset distributed with ggplot2 and the seaborn-data repository.

Please check the original source licences before reusing the data.

## Disclaimer

The notebooks are for learning and demonstration. The breast cancer notebook in particular is **not** a medical device and must not be used for real diagnosis.

## Feedback

Found a mistake or have an idea for the next dataset? Open an issue or reach out through the links above. If you find the notebooks useful, a star on the repo and an upvote on Kaggle are very much appreciated.
