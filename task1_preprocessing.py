import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# 1. Import the dataset and explore basic info
df = pd.read_csv(r'c:\Users\chait\Desktop\ELEVATE\Titanic-Dataset.csv')
print("Initial Shape:", df.shape)
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())
print("\nSummary Statistics:\n", df.describe())

# Drop irrelevant/high-null columns (Cabin has 687/891 missing values)
df_clean = df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'])

# 2. Handle missing values using median & mode imputation
df_clean['Age'] = df_clean['Age'].fillna(df_clean['Age'].median())
df_clean['Embarked'] = df_clean['Embarked'].fillna(df_clean['Embarked'].mode()[0])

# 5. Visualize outliers using boxplots (Before Removal)
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
sns.boxplot(y=df_clean['Age'], ax=axes[0, 0], color='skyblue').set_title('Age (Before Outlier Removal)')
sns.boxplot(y=df_clean['Fare'], ax=axes[0, 1], color='salmon').set_title('Fare (Before Outlier Removal)')

# Remove outliers using the Interquartile Range (IQR) method
def remove_outliers_iqr(dataframe, column):
    Q1 = dataframe[column].quantile(0.25)
    Q3 = dataframe[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return dataframe[(dataframe[column] >= lower_bound) & (dataframe[column] <= upper_bound)]

df_clean = remove_outliers_iqr(df_clean, 'Age')
df_clean = remove_outliers_iqr(df_clean, 'Fare')

# Visualize outliers using boxplots (After Removal)
sns.boxplot(y=df_clean['Age'], ax=axes[1, 0], color='lightgreen').set_title('Age (After Outlier Removal)')
sns.boxplot(y=df_clean['Fare'], ax=axes[1, 1], color='gold').set_title('Fare (After Outlier Removal)')
plt.tight_layout()
plt.savefig(r'c:\Users\chait\Desktop\ELEVATE\outliers_boxplot.png', dpi=150)
plt.show()

# 3. Convert categorical features into numerical using encoding
df_clean['Sex'] = df_clean['Sex'].map({'male': 0, 'female': 1})
df_clean = pd.get_dummies(df_clean, columns=['Embarked'], drop_first=True, dtype=int)

# 4. Standardize the numerical features
scaler = StandardScaler()
num_cols = ['Age', 'Fare', 'SibSp', 'Parch']
df_clean[num_cols] = scaler.fit_transform(df_clean[num_cols])

# Export cleaned dataset
df_clean.to_csv(r'c:\Users\chait\Desktop\ELEVATE\titanic_cleaned.csv', index=False)
print("\nFinal Cleaned Shape:", df_clean.shape)
print("Remaining Nulls:", df_clean.isnull().sum().sum())
print(df_clean.head())