# Task 1: Data Cleaning & Preprocessing (Titanic Dataset)

**Elevate Labs — AI & ML Internship (Ministry of MSME, Govt. of India)**

## 📌 Objective
The goal of this task is to clean, transform, and prepare raw real-world data (`Titanic-Dataset.csv`) so it is completely ready for Machine Learning models.

---

## 📂 Repository Contents
* `Titanic-Dataset.csv` — Original raw dataset (891 rows, 12 columns).
* `task1_preprocessing.py` — Complete Python script that performs exploration, cleaning, outlier removal, encoding, and scaling.
* `titanic_cleaned.csv` — Final processed, ML-ready dataset (718 rows, 9 numerical columns, 0 missing values).
* `outliers_boxplot.png` — Side-by-side boxplot comparison showing `Age` and `Fare` before and after outlier removal.
* `README.md` — Project documentation, setup instructions, and interview Q&A.

---

## 🛠️ Tools & Libraries Used
* **Python 3**
* **Pandas & NumPy** — Data loading, manipulation, and statistical calculations
* **Matplotlib & Seaborn** — Data visualization (boxplots)
* **Scikit-Learn** — Feature standardization (`StandardScaler`)

---

## 🔍 Step-by-Step Workflow (What I Did)

1. **Data Exploration & Feature Selection:**
   * Loaded the dataset (`891` rows, `12` columns) and inspected data types, summary statistics, and null counts.
   * Dropped `PassengerId`, `Name`, and `Ticket` (non-predictive identifiers), as well as `Cabin` because `687` out of `891` values (~77%) were missing.
2. **Handling Missing Values (Imputation):**
   * Imputed `177` missing values in `Age` using the **median (`28.0`)** so extreme ages would not skew the fill value.
   * Imputed `2` missing values in `Embarked` using the **mode (`'S'`)**.
3. **Outlier Detection & Removal (IQR Method):**
   * Visualized `Age` and `Fare` using boxplots to identify extreme anomalies.
   * Removed outliers falling outside $[Q_1 - 1.5 \times \text{IQR},\ Q_3 + 1.5 \times \text{IQR}]$, reducing the dataset from `891` rows to `718` clean rows.
4. **Categorical Encoding:**
   * Converted `Sex` into binary values (`male = 0`, `female = 1`).
   * Applied One-Hot Encoding (`drop_first=True`) to `Embarked`, creating `Embarked_Q` and `Embarked_S`.
5. **Feature Scaling (Standardization):**
   * Standardized numerical columns (`Age`, `Fare`, `SibSp`, `Parch`) using `StandardScaler` so all features have a mean ($\mu$) of `0` and standard deviation ($\sigma$) of `1`.

---

## 📊 Outlier Visualization (Before vs. After)
![Outliers Boxplot](outliers_boxplot.png)

---

## 🚀 How to Run This Project Locally

### 1. Clone the Repository
```bash
git clone [https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git](https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git)
cd YOUR-REPO-NAME