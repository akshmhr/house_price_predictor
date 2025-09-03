from textwrap import indent
from matplotlib import axis
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

# 1. Load the dataset
housing = pd.read_csv("housing.csv")

# 2. Create a Stratified test set
housing["income_cat"] = pd.cut(housing["median_income"],
                                bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
                                labels=[1, 2, 3, 4, 5])

split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

for train_index, test_index in split.split(housing, housing['income_cat']):
    strat_train_set = housing.iloc[train_index].drop("income_cat", axis=1)
    strat_test_set = housing.iloc[test_index].drop("income_cat", axis=1)

# We will on the copy on training data
housing = strat_train_set.copy()

# Seperate fetures and labels
housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)


# 4. Seperate Numerical and Categorical Columns
num_attribs = housing.drop("ocean_proximity", axis=1).columns.tolist()
cat_attribs = ["ocean_proximity"]

# 5. Let's make pipeline

# For numerical columns
num_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
])

# For categorical columns
cat_pipeline = Pipeline([
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# Construct the full pipeline
full_pipeline = ColumnTransformer([
            ("num", num_pipeline, num_attribs),
            ("cat", cat_pipeline, cat_attribs)
])

# 6. Transform the data

housing_prepared = full_pipeline.fit_transform(housing)
feature_names = full_pipeline.get_feature_names_out()
# print(feature_names)
housing_prepared_df = pd.DataFrame(housing_prepared, columns=feature_names, index= housing.index)
print(housing_prepared_df.head())

# 7. Train the model
# Linear Regression Model
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared,housing_labels)
lin_preds = lin_reg.predict(housing_prepared)
# lin_rmse = root_mean_squared_error(housing_labels, lin_preds)
lin_rmses = -cross_val_score(lin_reg, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
# print(f"The root mean square error for Linear Regression is {lin_rmse}")
print(pd.Series(lin_rmses).describe())
# mean     69204.322755


# Decision Tree
dec_reg = DecisionTreeRegressor()
dec_reg.fit(housing_prepared,housing_labels)
dec_preds = dec_reg.predict(housing_prepared)
# dec_rmse = root_mean_squared_error(housing_labels, dec_preds)
dec_rmses = -cross_val_score(dec_reg, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
# print(f"The root mean square error for Decision Tree is {dec_rmses}")
print(pd.Series(dec_rmses).describe())
# mean     68892.194450


# Random Forest Model
random_forest_reg = RandomForestRegressor()
random_forest_reg.fit(housing_prepared,housing_labels)
random_forest_preds = random_forest_reg.predict(housing_prepared)
# random_forest_rmse = root_mean_squared_error(housing_labels, random_forest_preds)
random_forest_rmses = -cross_val_score(random_forest_reg, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)
# print(f"The root mean square error for Random Forest is {random_forest_rmse}")
print(pd.Series(random_forest_rmses).describe())
# mean     49392.396363

