import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from datetime import datetime

# ==============================
# 1️⃣ Load Dataset
# ==============================
df = pd.read_csv("Stock_Prediction_2025.csv")

# ==============================
# 2️⃣ Preprocessing
# ==============================

# Create encoders
le_company = LabelEncoder()
le_sector = LabelEncoder()

# Encode columns
df['Company'] = le_company.fit_transform(df['Company'])
df['Sector'] = le_sector.fit_transform(df['Sector'])

# Features & Target
X = df[['Company', 'Sector', 'Open_Price', 'Close_Price', 'Volume', 'Sentiment_Score']]
y = df['Price_Next_Day']

# ==============================
# 3️⃣ Train-Test Split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# 4️⃣ Train Model
# ==============================
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("✅ Model Trained Successfully!")

# ==============================
# 5️⃣ Manual Prediction (Old Code – Same as Yours)
# ==============================

print("\n🔮 Enter Details for Prediction")

print("\nAvailable Companies:")
print(le_company.classes_)

company_name = input("\nEnter Company Name (exact spelling): ")

if company_name not in le_company.classes_:
    print("❌ Invalid Company Name!")
    exit()

print("\nAvailable Sectors:")
print(le_sector.classes_)

sector_name = input("\nEnter Sector Name (exact spelling): ")

if sector_name not in le_sector.classes_:
    print("❌ Invalid Sector Name!")
    exit()

open_price = float(input("Enter Open Price: "))
close_price = float(input("Enter Close Price: "))
volume = float(input("Enter Volume: "))
sentiment = float(input("Enter Sentiment Score (-1 to 1): "))

# Encode input
company_encoded = le_company.transform([company_name])[0]
sector_encoded = le_sector.transform([sector_name])[0]

input_data = np.array([[company_encoded, sector_encoded, open_price, close_price, volume, sentiment]])

prediction = model.predict(input_data)

print("\n📈 Predicted Next Day Stock Price:", round(prediction[0], 2))


# ==============================
# 6️⃣ Future Date Prediction (Added Only)
# ==============================

print("\n🔮 Future Date Prediction")

future_date_input = input("Enter Future Date (DD-MM-YYYY): ")

try:
    future_date = datetime.strptime(future_date_input, "%d-%m-%Y")
except ValueError:
    print("❌ Invalid Date Format! Use DD-MM-YYYY")
    exit()

# Take latest available data
latest_row = df.iloc[-1]

company_encoded = latest_row['Company']
sector_encoded = latest_row['Sector']
open_price = latest_row['Open_Price']
close_price = latest_row['Close_Price']
volume = latest_row['Volume']
sentiment = latest_row['Sentiment_Score']

future_input = np.array([[company_encoded, sector_encoded, open_price, close_price, volume, sentiment]])

future_prediction = model.predict(future_input)

print(f"\n📅 Predicted Stock Price on {future_date.date()} :", round(future_prediction[0], 2))
