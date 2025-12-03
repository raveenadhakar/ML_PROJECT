import pandas as pd
import numpy as np
import joblib

# -----------------
# Example Input Data
# -----------------
df = pd.DataFrame({
    'Suburb':[0.2069722879],
    'Rooms':[4],
    'Type_t':[False],
    'Type_u':[False],
    'Method_S':[True],
    'Distance':[11.2],
    'Bedrrom2':[3],
    'Bathroom':[3],
    'Car':[1],
    'Landsize':[500],
    'BuildingArea':[350],
    'YearBuilt':[1995],
    'CouncilArea_Bayseide':[True],
    'Regionname_Southern Metropolitan':[True],
    'Propertycount':[10579]
})

# -----------------
# Load Preprocessing Objects
# -----------------
scaler = joblib.load("saved_models/scaler.pkl")
features = joblib.load("saved_models/features.pkl")
pca = joblib.load("saved_models/pca.pkl")

df[['BuildingArea','Landsize']] = scaler.transform(df[['BuildingArea','Landsize']])
df['Propertycount'] = np.log(df['Propertycount'])

# -----------------
# Apply Feature Selection + PCA
# -----------------
df_new = features.transform(df)
df_final = pca.transform(df_new)

# -----------------
# Predict
# -----------------
from tensorflow.keras.models import load_model
model = load_model("saved_models/Model")

prediction = model.predict(df_final)

# -----------------
# Inverse scale prediction
# -----------------
from sklearn.preprocessing import MinMaxScaler

original_data = pd.read_csv("data/melb_data.csv")['Price']
sc = MinMaxScaler()
sc.fit(original_data.values.reshape(-1,1))

final_price = sc.inverse_transform(prediction)
print("Predicted Price:", final_price[0][0])