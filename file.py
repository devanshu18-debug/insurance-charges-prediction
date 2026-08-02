import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error

df = pd.read_csv("insurance.csv")
# print(df.head())
# print(df.info())
# print(df.describe())
# print(df.isnull().sum())
# print(df.columns)
# numeric_column = ['age','bmi','children','charges']
# for col in numeric_column:
#     plt.figure(figsize =(6,4))
#     # sns.histplot(df[col],kde=True)
#     sns.boxenplot(df[col])
# a = sns.countplot(df['children'])
# b = sns.countplot(x = df['smoker'])

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only = True),annot=True)
# plt.show()
df_cleaned = df.copy()
# print(df_cleaned.shape)
df_cleaned = df_cleaned.drop_duplicates()
# print(df_cleaned.shape)
# df_cleaned.dtypes
# x = df_cleaned['sex'].value_counts()
# print(x)
df_cleaned['sex'] = df_cleaned['sex'].map({"male" : 0,"female" : 1})
# a = df_cleaned['smoker'].value_counts()
# print(a)
df_cleaned['smoker'] = df_cleaned['smoker'].map({"no" : 0,"yes" : 1})
# print(df_cleaned.head())
df_cleaned.rename(columns={
    'sex' : 'is_female',
    'smoker' : 'is_smoker'
},inplace=True)
# print(df_cleaned.head())
df_cleaned = pd.get_dummies(
    df_cleaned,
    columns=['region'],
    dtype=int
)
# print(df_cleaned.head())
bins = [0, 18.5, 25, 30, float('inf')]
labels = ['Underweight', 'Normal', 'Overweight', 'Obese']

df_cleaned['BMI_Category'] = pd.cut(
    df_cleaned['bmi'],
    bins=bins,
    labels=labels
)
df_cleaned = pd.get_dummies(
    df_cleaned,
    columns=['BMI_Category'],
    dtype=int
)
# df_cleaned = df_cleaned.astype(int)
# print(df_cleaned.head())
# print(df_cleaned.columns)
cols = ['age','bmi','children']
scaler = StandardScaler()
df_cleaned[cols] = scaler.fit_transform(df_cleaned[cols])


# print(df_cleaned.head())
selected_features = [
    'age',
    'is_female',
    'bmi',
    'children',
    'is_smoker',
    'region_northeast',
    'region_northwest',
    'region_southeast',
    'region_southwest',
    'BMI_Category_Underweight',
    'BMI_Category_Normal',
    'BMI_Category_Overweight',
    'BMI_Category_Obese'
]
correlations = {
    feature: pearsonr(df_cleaned[feature], df_cleaned['charges'])[0]
    for feature in selected_features
}
correlation_df = pd.DataFrame(list(correlations.items()),columns = ['Feature','Person Corelation'])
correlation_df.sort_values(
    by = 'Person Corelation',
    ascending = False,
    inplace=True
    )
cat_features = [
    'is_female',
    'is_smoker',
    'region_northeast',
    'region_northwest',
    'region_southeast',
    'region_southwest',
    'BMI_Category_Underweight',
    'BMI_Category_Normal',
    'BMI_Category_Overweight',
    'BMI_Category_Obese'
]
num_features = [
    'age',
    'bmi',
    'children'
]
df_cleaned ["charges_bin"] = pd.qcut(df_cleaned['charges'],q = 4,labels=False)

alpha = 0.05
chi2_results = {}

for col in cat_features:
    contingency = pd.crosstab(df_cleaned[col], df_cleaned['charges_bin'])
    chi2_stat, p_val, _, _ = chi2_contingency(contingency)
    decision = 'Reject Null (Keep Feature)' if p_val < alpha else 'Accept Null (Drop Feature)'
    chi2_results[col] = {
        'chi2_stat': chi2_stat,
        'p_value': p_val,
        'decision': decision
    }

chi2_results_df = pd.DataFrame(chi2_results).T
# print(chi2_results_df)
final_df = df_cleaned[['age', 'is_female', 'bmi', 'children', 'is_smoker', 'region_southeast', 'BMI_Category_Obese']]
# print(final_df)
print(correlation_df)

X = final_df
y = df_cleaned['charges']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = LinearRegression()
model.fit(X_train,y_train)
predictions = model.predict(X_test)

print(r2_score(y_test,predictions))
print(mean_squared_error(y_test,predictions)**0.5)

for feature,coef in zip(X.columns,model.coef_):
    print(feature,coef)