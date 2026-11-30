# 🚬 Smoking Prediction: Exploratory Data Analysis & Machine Learning

A machine learning classification project designed to predict an individual's smoking status based on biological and clinical health indicators using **Logistic Regression** and **Decision Tree Classifier** (including hyperparameter tuning to address overfitting and class imbalance).

## 📁 Repository Structure

* `dataset/` — Folder containing the raw body signal / clinical health dataset used for analysis and modeling.
* `🚬_Smoking_Prediction_EDA_and_ML.ipynb` — Jupyter Notebook containing data exploration (EDA), preprocessing, model training, hyperparameter tuning, and performance evaluation.

## 📊 Dataset Overview

The dataset contains 55,000+ records (11,139 test samples: 7,027 non-smokers and 4,112 smokers) featuring physiological and clinical measurements, such as:
* **Body Metrics:** Age, height, weight, waist circumference, eyesight, and hearing
* **Vital & Blood Indicators:** Systolic/diastolic blood pressure, fasting blood sugar, cholesterol, triglycerides, HDL, LDL, and hemoglobin
* **Organ & Dental Health:** Serum creatinine, liver enzymes (AST, ALT, GGT), urine protein, dental caries, and tartar status
* **Target Variable:** Smoking status (`0.0` = Non-smoker, `1.0` = Smoker)

## 🛠️ Technologies Used

* **Language:** Python 3
* **Algorithms:** Logistic Regression, Decision Tree Classifier (`scikit-learn`)
* **Environment:** Google Colab / Jupyter Notebook
* **Libraries:** Pandas, NumPy, Matplotlib, Seaborn, Scikit-Learn

## 🚀 How to Run

1. Clone this repository to your local machine:

   git clone https://github.com/ahmadsahalscholar-hub/-Smoking-Prediction-EDA-and-ML

2. Navigate to the repository directory and open `🚬_Smoking_Prediction_EDA_and_ML.ipynb` using Jupyter Notebook, VS Code, or Google Colab.
3. Ensure the dataset file path points properly to the `dataset/` folder, then run all cells sequentially.

## 📈 Model Evaluation & Results

Three model configurations were trained and evaluated on 11,139 test samples:

| Model | Key Parameters / Notes | Train Accuracy | Test Accuracy | Smoker Recall (`1.0`) |
| :--- | :--- | :---: | :---: | :---: |
| **Logistic Regression** | Baseline model | `73.17%` | `71.86%` | `56%` (`0.56`) |
| **Decision Tree (Baseline)** | `random_state=55` *(Overfitting)* | `100.00%` | **`78.05%`** | — |
| **Decision Tree (Tuned)** | `criterion='gini'`, `max_depth=10`, `min_samples_leaf=150`, `class_weight='balanced'` | `74.70%` | `73.18%` | **`86%`** (`0.86`) |

### Key Takeaways
* **Raw Accuracy:** The untuned Decision Tree achieved the highest test accuracy at **78.05%**, though a 100% training score indicated overfitting.
* **Balanced Detection (Hyperparameter Tuning):** Tuning the Decision Tree with `class_weight='balanced'`, `max_depth=10`, and `min_samples_leaf=150` successfully eliminated overfitting and boosted **Smoker (`1.0`) recall from 56% (Logistic Regression) to 86%**, improving overall F1-score for the minority class from `0.59` to `0.70`.
