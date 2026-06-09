import pandas as pd

# Load dataset
df = pd.read_csv("data/solar_data.csv")

# Convert datetime (fix warning also)
df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'], dayfirst=True)

# Remove duplicates
df = df.drop_duplicates()

# Sort data (important for time-based data)
df = df.sort_values(by='DATE_TIME')

# Remove invalid values
df = df[df['AC_POWER'] >= 0]
df = df[df['DC_POWER'] >= 0]

# OPTIONAL (recommended): remove night data
df = df[df['AC_POWER'] > 0]

# Feature engineering
df['hour'] = df['DATE_TIME'].dt.hour
df['day'] = df['DATE_TIME'].dt.day
df['month'] = df['DATE_TIME'].dt.month

# Drop unnecessary columns
df = df.drop(['SOURCE_KEY'], axis=1)

# Final check
print(df.head())
print(df.info())