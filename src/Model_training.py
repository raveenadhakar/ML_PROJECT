import pandas as pd
import tensorflow as tf
import warnings
warnings.filterwarnings('ignore')

# -----------------
# Load Training Data
# -----------------
train_data = pd.read_csv("data/Training_data.csv")

x_train = train_data.iloc[:, :-1]
y_train = train_data.iloc[:, -1]

# -----------------
# Model Architecture
# -----------------
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

ffnn_model = Sequential([
    Dense(15, activation='relu'),
    Dropout(0.5),

    Dense(13, activation='relu'),
    Dropout(0.3),

    Dense(12, activation='relu'),
    Dropout(0.2),

    Dense(12, activation='relu'),

    Dense(1, activation='linear')
])

ffnn_model.compile(optimizer='adam',
                   loss='mean_squared_error',
                   metrics=['mean_absolute_error'])

# -----------------
# Training
# -----------------
ffnn_model.fit(x_train, y_train, batch_size=16, epochs=25)

# -----------------
# Validation
# -----------------
val_data = pd.read_csv("data/Test_data.csv")
x_val = val_data.iloc[:, :-1]
y_val = val_data.iloc[:, -1]

history = ffnn_model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=25,
    batch_size=16
)

# -----------------
# Save Model
# -----------------
ffnn_model.save("saved_models/Model")

# -----------------
# ML Model Comparison
# -----------------
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error

lr = LinearRegression()
rfr = RandomForestRegressor(random_state=123)
svr = SVR()
dtr = DecisionTreeRegressor(random_state=123)

models = [("Random Forest", rfr), ("Linear Regression", lr),
          ("SVR", svr), ("Decision Tree", dtr)]

for name, m in models:
    m.fit(x_train, y_train)
    preds = m.predict(x_val)
    mae = mean_absolute_error(y_val, preds)
    print(f"{name} MAE: {mae}")