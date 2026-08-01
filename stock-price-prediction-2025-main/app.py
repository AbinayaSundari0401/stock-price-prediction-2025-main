

from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score 
from xgboost import XGBRegressor       
import plotly.express as px
import plotly.io as pio 
import json
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'rithika_secret'

# --- 1. Dataset Loading & Training ---
df = pd.read_csv("Stock_Prediction_2025.csv")
le_company = LabelEncoder()
le_sector = LabelEncoder()

df['Comp_Enc'] = le_company.fit_transform(df['Company'])
df['Sect_Enc'] = le_sector.fit_transform(df['Sector'])

features = ['Comp_Enc', 'Sect_Enc', 'Open_Price', 'Close_Price', 'Volume']
X = df[features]
y = df['Price_Next_Day']

# Hybrid Algorithms Training
model_rf = RandomForestRegressor(n_estimators=100).fit(X, y)
model_lr = LinearRegression().fit(X, y)
model_gb = GradientBoostingRegressor().fit(X, y)
model_xgb = XGBRegressor(n_estimators=100, learning_rate=0.1).fit(X, y)

# Accuracy calculation
y_pred_hybrid = (model_rf.predict(X) + model_lr.predict(X) + 
                 model_gb.predict(X) + model_xgb.predict(X)) / 4
final_r2_score = round(r2_score(y, y_pred_hybrid), 4)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        session['user'] = request.form['name']
        return redirect(url_for('dashboard'))
    return render_template('login.html')

@app.route('/dashboard', methods=['GET', 'POST'])
def dashboard():
    companies = sorted(le_company.classes_)
    sectors = sorted(le_sector.classes_)
    prediction = None
    emoji_type = ""
    msg = ""
    target_date = ""

    if request.method == 'POST':
        try:
            comp_name = request.form['company']
            sect_name = request.form['sector']
            open_p = float(request.form['open'])
            close_p = float(request.form['close'])
            vol = float(request.form['volume'])
            target_date = request.form['date']

            comp = le_company.transform([comp_name])[0]
            sect = le_sector.transform([sect_name])[0]

            inp_df = pd.DataFrame([[comp, sect, open_p, close_p, vol]], columns=features)

            # Prediction Logic
            res = (model_rf.predict(inp_df)[0] + 
                   model_lr.predict(inp_df)[0] + 
                   model_gb.predict(inp_df)[0] + 
                   model_xgb.predict(inp_df)[0]) / 4
            
            prediction = round(res, 2)

            # --- UPDATED ENGLISH MESSAGES (Professional Grammar) ---
            if prediction > (close_p + 10):
                emoji_type = "happy"
                msg = f"On {target_date}, the stock trend looks positive. This seems like a smart investment opportunity!"
            elif prediction < (close_p - 10):
                emoji_type = "sad"
                msg = f"Warning: On {target_date}, the price is expected to fall. It is advisable not to invest right now."
            else:
                emoji_type = "neutral"
                msg = f"On {target_date}, the market appears steady. We can monitor the performance for now."
        except Exception as e:
            print(f"Error: {e}")
            msg = "Input error: Please ensure the company name and values are correct."

    return render_template('dashboard.html', prediction=prediction, emoji_type=emoji_type, 
                           msg=msg, companies=companies, sectors=sectors, date=target_date,
                           accuracy=final_r2_score)

@app.route('/graph')
def graph():
    recent_df = df.tail(30).copy()
    fig = px.line(recent_df, x='Date', y='Close_Price', title='Stock Price Trends 2026', markers=True)
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="white"))
    graph_json = pio.to_json(fig) 
    return render_template('graph.html', graph_json=graph_json)

if __name__ == '__main__':
    app.run(debug=True)