import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/solar_data.csv")

# ---------------- PREPROCESSING ---------------- #

df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'], dayfirst=True)

df = df.drop_duplicates()
df = df.sort_values(by='DATE_TIME')

df = df[df['AC_POWER'] >= 0]
df = df[df['DC_POWER'] >= 0]

# Optional: remove night data
df = df[df['AC_POWER'] > 0]

# ---------------- FEATURE ENGINEERING ---------------- #

df['hour'] = df['DATE_TIME'].dt.hour
df['day'] = df['DATE_TIME'].dt.day
df['month'] = df['DATE_TIME'].dt.month

df['is_day'] = df['hour'].apply(lambda x: 1 if 6 <= x <= 18 else 0)

df = df.drop(['SOURCE_KEY'], axis=1)

# ---------------- FEATURES & TARGET ---------------- #

X = df[['hour', 'day', 'month', 'is_day']]
y = df['AC_POWER']

# ---------------- TRAIN TEST SPLIT ---------------- #

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- SCALING (IMPORTANT FOR KNN) ---------------- #

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------- MODEL ---------------- #

model = KNeighborsRegressor(n_neighbors=2)

model.fit(X_train, y_train)

# ---------------- PREDICTION ---------------- #

y_pred = model.predict(X_test)

# ---------------- EVALUATION ---------------- #

print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# ---------------- SAVE MODEL ---------------- #

joblib.dump(model, "knn_model.pkl")

# ---------------- VISUALIZATION ---------------- #

plt.scatter(y_test, y_pred, alpha=0.3)

plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color='red')

plt.xlabel("Actual AC Power")
plt.ylabel("Predicted AC Power")
plt.title("KNN: Actual vs Predicted")
plt.show()