# -*- coding: utf-8 -*-
"""
Created on Wed Nov 12 20:20:02 2025

@author: Sobala
"""

# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error

dataset=pd.read_csv(r"C:\Users\Sobala\Desktop\rozwoj\python\pliki\Car_Prices_Poland_Kaggle.csv")

dataset.head(10)
dataset.tail(10)

dataset.info()
dataset_inf=dataset.describe()
dataset.shape

# Dropping the index column
data=dataset.drop(dataset.columns[0],axis=1)


data.isnull().sum()
data.fillna('no data',inplace=True)

# Removing cars from the DataFrame whose years are the least frequent, specifically years below 2000
data["year"].value_counts()
data=data[data["year"]>1999]

# Creating a new column by combining the 'make' and 'model' columns
data["car"]=data["mark"]+ " " + data["model"]

# Keeping only the cars that appear at least 50 times in the DataFrame
model_count=pd.DataFrame(data[['car']].value_counts())
over_50 = [' '.join(item) for item in model_count.loc[model_count['count'] > 49].index]
data=data[data['car'].isin(over_50)]



# creating function to remove outliers
def remove_outliers(df, group_cols, target_col):
    """
    Removes outliers based on the IQR method for data grouped by group_cols.

    df: DataFrame – input data
    group_cols: list – list of columns to group by (e.g., ['car', 'year'])
    target_col: str – column in which to search for outliers (e.g., 'price')

    Returns: DataFrame without outliers
    """
    # Calculate Q1, Q3 and IQR
    grouped = df.groupby(group_cols)[target_col]
    Q1 = grouped.transform(lambda x: x.quantile(0.25))
    Q3 = grouped.transform(lambda x: x.quantile(0.75))
    IQR = Q3 - Q1
    
    # Calculate lower and upper bounds
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Filter out the outliers
    mask = (df[target_col] >= lower_bound) & (df[target_col] <= upper_bound)

    return df[mask]

# removing outliers
clean_data=remove_outliers(data,['car','year'],'price')

data_year = 2022
clean_data['age'] = data_year - clean_data['year']

cleaned_dataset_inf=clean_data.describe()

plt.hist(clean_data['price'],bins=6, range=(900,500000))



clean_data['log_price'] = np.log(clean_data['price'])

# One-hot encoding 
df_encoded = pd.get_dummies(clean_data, columns=['fuel'], drop_first=False)




## separate regression model for each car, linear regression and XGBoost



def rmse(y_true, y_pred):
    try:
        return mean_squared_error(y_true, y_pred, squared=False)
    except TypeError:
        return np.sqrt(mean_squared_error(y_true, y_pred))


# linear regression
results_lin = []
models_lin = {} 



for car, group in df_encoded.groupby(['car']):
 
    # age + fuel as features
    X = group.drop(columns=['mark', 'model', 'generation_name', 'year', 'mileage','vol_engine','city','province','price','car','log_price'])
    y = group['log_price']
   
    model_reg = LinearRegression()
   
    model_reg.fit(X, y)
    
    models_lin[car] = model_reg

    # Depreciation from age coefficient
    log_rate = model_reg.coef_[X.columns.get_loc('age')]
    depreciacion = 1 - np.exp(log_rate)
    
    r2_score = model_reg.score(X, y)

    
    r2_cv = cross_val_score(model_reg, X, y, cv=5, scoring='r2').mean()
    
    
    y_pred = model_reg.predict(X)
    rmse_log_train = rmse(y, y_pred)

    
    mse_cv = -cross_val_score(model_reg, X, y, cv=5, scoring='neg_mean_squared_error').mean()
    rmse_log_cv = np.sqrt(mse_cv)

    results_lin.append({
        'car': car,
        'year_depreciacion_%': round(depreciacion * 100, 2),
        'observation count': len(group),
        'rates': dict(zip(X.columns, model_reg.coef_.round(4))),
        'r2': round(r2_score, 4),
        'r2_cv': round(r2_cv, 4),
        'rmse_log_train': round(rmse_log_train, 4),
        'rmse_log_cv': round(rmse_log_cv, 4),
        'approx_error_%': round((np.exp(rmse_log_cv) - 1) * 100, 2)
    })

# show results
df_results_lin_reg = pd.DataFrame(results_lin)


# XGBoost

from xgboost import XGBRegressor



results_xgb = []

models_xgb = {}

for car, group in df_encoded.groupby(['car']):
    
    # cechy + target
    X = group.drop(columns=[
        'mark', 'model', 'generation_name', 'year', 'mileage',
        'vol_engine', 'city', 'province', 'price', 'car', 'log_price'
    ])
    y = group['log_price']

    # inicjalizacja modelu XGBoost
    model_reg = XGBRegressor(
        n_estimators=100,        
        max_depth=4,             
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,              
        enable_categorical=False
    )
    
    # dopasowanie modelu na całym zbiorze
    model_reg.fit(X, y)
    y_pred = model_reg.predict(X)

    # zapis modelu
    models_xgb[car] = model_reg

    # feature importances
    importances = dict(zip(X.columns, model_reg.feature_importances_.round(4)))

    # metryki treningowe
    r2_score_train = model_reg.score(X, y)
    rmse_log_train = np.sqrt(mean_squared_error(y, y_pred))

    # przybliżone CV
    try:
        r2_cv = cross_val_score(
            model_reg, X, y, cv=3, scoring='r2', n_jobs=-1
        ).mean()
        mse_cv = -cross_val_score(
            model_reg, X, y, cv=3, scoring='neg_mean_squared_error', n_jobs=-1
        ).mean()
        rmse_log_cv = np.sqrt(mse_cv)
        approx_error = round((np.exp(rmse_log_cv) - 1) * 100, 2)
    except:
        r2_cv = None
        rmse_log_cv = None
        approx_error = None

    results_xgb.append({
        'car': car,
        'year_depreciacion_%': None,  
        'observation count': len(group),
        'rates': importances,
        'r2': round(r2_score_train, 4),
        'r2_cv': None if r2_cv is None else round(r2_cv, 4),
        'rmse_log_train': round(rmse_log_train, 4),
        'rmse_log_cv': None if rmse_log_cv is None else round(rmse_log_cv, 4),
        'approx_error_%': approx_error
    })

# wynikowy DataFrame
df_results_xgb = pd.DataFrame(results_xgb)





from scipy.stats import wilcoxon

summary = pd.DataFrame({
    'metric': ['r2_cv', 'rmse_log_cv', 'approx_error_%'],
    'lr_mean': [
        df_results_lin_reg['r2_cv'].mean(),
        df_results_lin_reg['rmse_log_cv'].mean(),
        df_results_lin_reg['approx_error_%'].mean()
    ],
    'lr_median': [
        df_results_lin_reg['r2_cv'].median(),
        df_results_lin_reg['rmse_log_cv'].median(),
        df_results_lin_reg['approx_error_%'].median()
    ],
    'xgb_mean': [
        df_results_xgb['r2_cv'].mean(),
        df_results_xgb['rmse_log_cv'].mean(),
        df_results_xgb['approx_error_%'].mean()
    ],
    'xgb_median': [
        df_results_xgb['r2_cv'].median(),
        df_results_xgb['rmse_log_cv'].median(),
        df_results_xgb['approx_error_%'].median()
    ]
})

print("mean and median comparison:")
print(summary.round(4))


# Wilcoxon test
compare = pd.DataFrame({
    'car': df_results_lin_reg['car'],
    'rmse_lr': df_results_lin_reg['rmse_log_cv'],
    'rmse_xgb': df_results_xgb['rmse_log_cv']
})

stat, p = wilcoxon(compare['rmse_lr'], compare['rmse_xgb'])
print("\n Wilcoxon test (RMSE log CV):")
print(f"stat={stat:.4f}, p={p:.4f}")
if p < 0.05:
    print("the difference between models is statistically significant")
else:
    print("No significant statistical difference between models")
    
    


import matplotlib.pyplot as plt


rmse_df = pd.DataFrame({
    'Linear Regression': df_results_lin_reg['rmse_log_cv'],
    'XGBoost': df_results_xgb['rmse_log_cv']
})


plt.figure(figsize=(8, 5))
rmse_df.boxplot()
plt.ylabel("RMSE (log price, CV)")
plt.title("RMSE CV comparison: Linear Regression vs XGBoost")
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()


## predicting price for X years

def predict_price(car, fuel_type, price_today, years, df_results):
    # Filter the appropriate model
    chosen_car = df_results[df_results['car'] == car]
    if chosen_car.empty:
        return "No data for this model"
    
    if float(chosen_car.iloc[0]['r2_cv']) < 0.5:
        return f"Model for '{car}' is too weak - r2 under 0.5"
    
    if float(chosen_car.iloc[0]['approx_error_%']) > 25:
        return f"Model for {car} has too high error - approx error over 25%"

    # get depreciation and coefficient
    dep = chosen_car.iloc[0]['year_depreciacion_%'] / 100   
    coef_dict = chosen_car.iloc[0]['rates']


    # fuel correction
    fuel_col = f'fuel_{fuel_type}'
    
    if fuel_col not in list(coef_dict.keys())[1:]: 
        return f"Error: fuel_type '{fuel_type}' invalid."
   

    coef_fuel = coef_dict.get(fuel_col, 0)

    # calculate value
    predicted_value = price_today * ((1 - dep) ** years) * np.exp(coef_fuel)
    return round(predicted_value, 2)


# predicting
car_brand = ('opel zafira',)
car_fuel = 'Gasoline'
price_today=42000
years=2
df_results=df_results_lin_reg

final_price=predict_price(car_brand, car_fuel, price_today, years, df_results)

print(final_price)



## predicting price for specific car 


def predict_price2(car: str, age: int, fuel_type: str, models: dict, df_results: pd.DataFrame):
    
    #Validation and model quality check
    
    chosen_car_results = df_results[df_results['car'] == car]
    
    if chosen_car_results.empty:
        return f"No analytical data for model: '{car}'"
    
    r2_cv = chosen_car_results.iloc[0]['r2_cv']
    error_perc = chosen_car_results.iloc[0]['approx_error_%']
    
    if r2_cv < 0.5:
        return f"Model for '{car}' is too weak (R² CV = {r2_cv:.2f} < 0.5)"
    
    if error_perc > 25:
        return f"Model for '{car}' has too high error (CV Error ≈ {error_perc:.2f}% > 25%)"


    if car not in models:
        return f"Trained model object not found for: '{car}'"
    
 
    specific_model = models[car]
    
    # Prepare input data (X_new) for the model
    
    expected_features = specific_model.feature_names_in_
    
    data_for_prediction = {feature: [0] for feature in expected_features}

    data_for_prediction['age'] = [age]

    fuel_column_name = f'fuel_{fuel_type}'
    if fuel_column_name in data_for_prediction:
        data_for_prediction[fuel_column_name] = [1]
    else:
        return f"Invalid fuel type: '{fuel_type}'. Available for this model: {[col.replace('fuel_', '') for col in expected_features if 'fuel_' in col]}"


    X_new = pd.DataFrame(data_for_prediction, columns=expected_features)
    
    #Perform prediction and return the result
    
    predicted_log_price = specific_model.predict(X_new)
    
    predicted_price = np.exp(predicted_log_price)
    
    return round(predicted_price[0], 2)


# predicting 

car_brand = ('opel zafira',)
car_age = 10
car_fuel = 'Gasoline'


final_price2 = predict_price2(
    car=car_brand,
    age=car_age,
    fuel_type=car_fuel,
    models=models_lin,
    df_results=df_results_lin_reg
)


print(final_price2)