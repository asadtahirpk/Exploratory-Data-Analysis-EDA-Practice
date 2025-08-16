# Exploratory Data Analysis (EDA) Practice

## 📌 Overview

This repository contains my **practice work on Exploratory Data Analysis (EDA)**. The objective of this practice was to understand and implement the core steps of EDA using Python libraries such as **Pandas, NumPy, Matplotlib, and Seaborn**.

### What is EDA?

EDA helps in:
- Understanding the dataset structure
- Identifying missing values and outliers
- Exploring relationships between variables
- Preparing the data for further modeling

## 🛠️ Tools & Libraries Used

- **Python** - Programming language
- **Pandas** - Data manipulation & cleaning
- **NumPy** - Numerical operations
- **Matplotlib** - Data visualization
- **Seaborn** - Statistical data visualization

## 📂 EDA Workflow

### 🔹 1. Data Loading

Imported dataset and performed initial exploration:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("data.csv")

# Basic information
print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
df.head()
```

### 🔹 2. Data Understanding

Explored the dataset structure and characteristics:

```python
# Dataset information
df.info()           # Data types & missing values
df.describe()       # Summary statistics
df.columns          # List of all features
df.dtypes          # Data types of each column
```

### 🔹 3. Data Cleaning

#### Handling Missing Values
```python
# Check for missing values
print(df.isnull().sum())

# Handle missing data
df.dropna()         # Remove rows with missing values
df.fillna(method='forward')  # Forward fill
df.fillna(df.mean())         # Fill with mean
```

#### Removing Duplicates
```python
# Check for duplicates
print(f"Duplicate rows: {df.duplicated().sum()}")

# Remove duplicates
df = df.drop_duplicates()
```

#### Handling Outliers
```python
# Filter outliers (example with Age column)
df_filtered = df[df["Age"] < 100]

# Using IQR method
Q1 = df['column'].quantile(0.25)
Q3 = df['column'].quantile(0.75)
IQR = Q3 - Q1
df_clean = df[(df['column'] >= Q1 - 1.5*IQR) & (df['column'] <= Q3 + 1.5*IQR)]
```

#### Data Type Conversion
```python
# Convert data types where needed
df['column'] = df['column'].astype('category')
df['date_column'] = pd.to_datetime(df['date_column'])
```

### 🔹 4. Univariate Analysis

#### Numerical Columns
```python
# Distribution analysis
plt.figure(figsize=(12, 8))

# Histogram
plt.subplot(2, 2, 1)
plt.hist(df['numerical_column'], bins=30, alpha=0.7)
plt.title('Distribution of Numerical Column')

# Box plot for outlier detection
plt.subplot(2, 2, 2)
plt.boxplot(df['numerical_column'])
plt.title('Box Plot - Outlier Detection')

# KDE plot
plt.subplot(2, 2, 3)
sns.kdeplot(df['numerical_column'])
plt.title('Density Plot')

plt.tight_layout()
plt.show()
```

#### Categorical Columns
```python
# Frequency analysis
print(df['categorical_column'].value_counts())

# Bar plot
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='categorical_column')
plt.title('Count Plot of Categorical Column')
plt.xticks(rotation=45)
plt.show()
```

### 🔹 5. Bivariate & Multivariate Analysis

#### Numerical vs Numerical
```python
# Scatter plot
plt.figure(figsize=(10, 6))
plt.scatter(df['num_col1'], df['num_col2'], alpha=0.6)
plt.xlabel('Numerical Column 1')
plt.ylabel('Numerical Column 2')
plt.title('Scatter Plot: Relationship Analysis')
plt.show()

# Correlation matrix
correlation_matrix = df.corr()
plt.figure(figsize=(12, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Heatmap')
plt.show()
```

#### Categorical vs Numerical
```python
# Box plot
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='categorical_column', y='numerical_column')
plt.title('Box Plot: Categorical vs Numerical')
plt.xticks(rotation=45)
plt.show()

# Violin plot
plt.figure(figsize=(10, 6))
sns.violinplot(data=df, x='categorical_column', y='numerical_column')
plt.title('Violin Plot: Distribution by Category')
plt.xticks(rotation=45)
plt.show()
```

#### Categorical vs Categorical
```python
# Cross tabulation
crosstab = pd.crosstab(df['cat_col1'], df['cat_col2'])
print(crosstab)

# Grouped bar plot
crosstab.plot(kind='bar', stacked=False, figsize=(12, 6))
plt.title('Cross Tabulation: Categorical Variables')
plt.xticks(rotation=45)
plt.legend(title='Category 2')
plt.show()
```

### 🔹 6. Feature Engineering

```python
# Log transformation for skewed variables
df["fare_log"] = np.log(df["fare"] + 1)  # Adding 1 to handle zero values

# Creating new features
df['age_group'] = pd.cut(df['age'], bins=[0, 18, 35, 50, 100], 
                        labels=['Child', 'Young Adult', 'Adult', 'Senior'])

# Encoding categorical variables
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['category_encoded'] = le.fit_transform(df['category'])

# Normalization
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df['normalized_column'] = scaler.fit_transform(df[['numerical_column']])
```

### 🔹 7. Data Visualization

```python
# Comprehensive visualization
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Distribution plot
sns.histplot(df['numerical_column'], kde=True, ax=axes[0,0])
axes[0,0].set_title('Distribution Plot')

# Box plot
sns.boxplot(y=df['numerical_column'], ax=axes[0,1])
axes[0,1].set_title('Box Plot for Outliers')

# Bar chart
df['categorical_column'].value_counts().plot(kind='bar', ax=axes[0,2])
axes[0,2].set_title('Categorical Distribution')

# Correlation heatmap
sns.heatmap(df.corr(), annot=True, cmap='viridis', ax=axes[1,0])
axes[1,0].set_title('Correlation Matrix')

# Scatter plot
axes[1,1].scatter(df['col1'], df['col2'])
axes[1,1].set_title('Scatter Plot')

# Violin plot
sns.violinplot(data=df, x='category', y='numerical', ax=axes[1,2])
axes[1,2].set_title('Violin Plot')

plt.tight_layout()
plt.show()
```

### 🔹 8. Key Insights & Learnings

#### Statistical Insights
- **Normal Distribution**: Bell curve indicates normally distributed data
- **Dispersion**: Values close to mean indicate low dispersion
- **Outliers**: Identified using box plots and IQR methods
- **Correlation**: Strong relationships identified through heatmaps

#### Data Quality Findings
- Missing value patterns and treatment strategies
- Duplicate record identification and removal
- Outlier detection and handling approaches
- Data type optimization for better performance

#### Relationships Discovered
- Categorical vs numerical variable interactions
- Feature correlations and multicollinearity issues
- Distribution patterns across different categories

## 📊 Sample Visualizations

The analysis includes various types of visualizations:
- **Histograms** for distribution analysis
- **Box plots** for outlier detection
- **Correlation heatmaps** for relationship analysis
- **Scatter plots** for numerical relationships
- **Bar charts** for categorical distributions
- **Violin plots** for distribution by categories

## 🔍 Key Techniques Applied

1. **Data Quality Assessment**
   - Missing value analysis
   - Duplicate detection
   - Outlier identification

2. **Statistical Analysis**
   - Descriptive statistics
   - Distribution analysis
   - Correlation analysis

3. **Visualization Techniques**
   - Univariate plotting
   - Bivariate analysis
   - Multivariate exploration

4. **Feature Engineering**
   - Log transformations
   - Categorical encoding
   - Feature creation

## ✅ Conclusion

This EDA practice significantly improved my skills in:

- **Data Cleaning & Preprocessing**: Systematic approach to handle missing values, duplicates, and outliers
- **Statistical Analysis**: Understanding distributions, correlations, and relationships
- **Data Visualization**: Creating meaningful plots for data exploration
- **Feature Engineering**: Transforming and creating features for better analysis
- **Pattern Recognition**: Identifying trends and insights from data

### Key Takeaways

EDA is a **critical first step** in any data science workflow because it:
- Ensures data quality and reliability
- Provides deep understanding of the dataset
- Guides feature selection and engineering decisions
- Informs modeling strategy and approach
- Helps identify potential issues early in the process

## 🚀 Next Steps

- Apply advanced statistical tests
- Implement automated EDA tools
- Practice with larger, more complex datasets
- Integrate EDA findings into machine learning pipelines

---

*This repository demonstrates practical implementation of EDA techniques and serves as a reference for future data science projects.*