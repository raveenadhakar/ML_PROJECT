import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# -----------------
# Load dataset
# -----------------
dataset = pd.read_csv("data/melb_data.csv")
data = dataset.copy()

# -----------------
# Initial Cleanup
# -----------------
data.drop(['Address','SellerG','Date','Postcode','Lattitude','Longtitude'], axis=1, inplace=True)
data.dropna(subset=['Car'], inplace=True)

data['YearBuilt'] = pd.to_numeric(data['YearBuilt'], errors='coerce')
data['BuildingArea'] = pd.to_numeric(data['BuildingArea'], errors='coerce')

data['BuildingArea'].fillna(data['BuildingArea'].mean(), inplace=True)
data['CouncilArea'] = data['CouncilArea'].fillna(data['CouncilArea'].mode()[0])
data['Landsize'] = data['Landsize'].replace(0, data['Landsize'].mean())

# -----------------
# Target & Features
# -----------------
y = pd.DataFrame(data['Price'])
x = data.drop(['Price'], axis=1)

# -----------------
# Scaling Target
# -----------------
from sklearn.preprocessing import MinMaxScaler
y = MinMaxScaler().fit_transform(y)

# -----------------
# Encoding Categorical Variables
# -----------------
from category_encoders import TargetEncoder
x[['Suburb']] = TargetEncoder().fit_transform(x[['Suburb']], y)

top_n = x['CouncilArea'].value_counts().nlargest(12).index
x['CouncilArea'] = x['CouncilArea'].apply(lambda val: val if val in top_n else 'Other')

x_enc = pd.get_dummies(x, columns=['Type','Method','CouncilArea','Regionname'], drop_first=True)

# -----------------
# Impute YearBuilt Using KNN
# -----------------
from sklearn.impute import KNNImputer

imputer = KNNImputer(n_neighbors=10)
new_yearbuilt_values = imputer.fit_transform(
    x_enc[['YearBuilt','Suburb','CouncilArea_Bayside','CouncilArea_Boroondara',
           'CouncilArea_Darebin','CouncilArea_Glen Eira','CouncilArea_Maribyrnong',
           'CouncilArea_Moonee Valley','CouncilArea_Moreland','CouncilArea_Other',
           'CouncilArea_Port Phillip','CouncilArea_Stonnington','CouncilArea_Yarra']]
)

x_enc['YearBuilt'] = new_yearbuilt_values[:, 0]

# -----------------
# Scaling Numerical Features
# -----------------
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

x_enc[['BuildingArea','Landsize']] = scaler.fit_transform(x_enc[['BuildingArea','Landsize']])

import numpy as np
x_enc['Propertycount'] = np.log(x_enc['Propertycount'])

# Save scaler
import joblib
joblib.dump(scaler, "saved_models/scaler.pkl")

# -----------------
# Feature Selection + PCA
# -----------------
from sklearn.feature_selection import RFE
from sklearn.ensemble import AdaBoostRegressor
from sklearn.decomposition import PCA

model = AdaBoostRegressor(random_state=123)
best_feature_select = RFE(estimator=model, n_features_to_select=29, step=1)
best_feature_select.fit(x_enc, y)

x_pre_final = best_feature_select.transform(x_enc)

pca = PCA(n_components=15)
x_final = pca.fit_transform(x_pre_final)

joblib.dump(best_feature_select, "saved_models/features.pkl")
joblib.dump(pca, "saved_models/pca.pkl")

# -----------------
# Train/Test Split
# -----------------
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x_final, y, test_size=0.2, random_state=123)

train_data = pd.DataFrame(x_train)
train_data['Price'] = y_train
train_data.to_csv("data/Training_data.csv", index=False)

test_data = pd.DataFrame(x_test)
test_data['Price'] = y_test
test_data.to_csv("data/Test_data.csv", index=False)

