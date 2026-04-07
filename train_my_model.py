import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
import os

# 1. Setup Paths
DATA_PATH = "./dataset/uber.csv"
MODEL_DIR = "./models"
MODEL_FILE = os.path.join(MODEL_DIR, "decision_tree_model.pkl")

print("--- Starting Training Grind ---")

# 2. Load and Clean
if not os.path.exists(DATA_PATH):
    print(f"Error: {DATA_PATH} not found!")
    exit()

df = pd.read_csv(DATA_PATH)
df = df.drop(['Unnamed: 0', 'key'], axis=1)
df.dropna(inplace=True)

# 3. Feature Engineering (Match what main.py expects)
df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
df['month'] = df['pickup_datetime'].dt.month
df['year'] = df['pickup_datetime'].dt.year
df['day_of_the_week'] = df['pickup_datetime'].dt.weekday
df['pickup_hour'] = df['pickup_datetime'].dt.hour

# Simple Euclidean/Haversine approx for distance
def get_dist(lat1, lon1, lat2, lon2):
    return np.sqrt((lat2-lat1)**2 + (lon2-lon1)**2) * 111 # rough km conversion

df['dist_km'] = get_dist(df['pickup_latitude'], df['pickup_longitude'], 
                         df['dropoff_latitude'], df['dropoff_longitude'])

# 4. Train
X = df[['passenger_count', 'dist_km', 'month', 'year', 'day_of_the_week', 'pickup_hour']]
y = df['fare_amount']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeRegressor(max_depth=10)
model.fit(X_train, y_train)

# 5. Save the Booster
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

with open(MODEL_FILE, "wb") as f:
    pickle.dump(model, f)

print(f"Success! Model saved to {MODEL_FILE}")
print(f"Compatibility Check: Scikit-Learn {model.__getstate__() is not None}")