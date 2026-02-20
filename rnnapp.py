import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Data
data = np.array([110,125,133,146,158,172,187,196,210]).reshape(-1,1)

# Scaling
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

# Create sequences
def create_sequences(data, steps=3):
    X, y = [], []
    for i in range(len(data)-steps):
        X.append(data[i:i+steps])
        y.append(data[i+steps])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled_data, 3)

# Model
model = Sequential([
    LSTM(50, activation='relu', input_shape=(3,1)),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=300, verbose=0)

# Forecast next 10 values
forecast = []
input_seq = scaled_data[-3:]

for _ in range(10):
    pred = model.predict(input_seq.reshape(1,3,1), verbose=0)
    forecast.append(pred[0,0])
    input_seq = np.append(input_seq[1:], pred).reshape(-1,1)

forecast = scaler.inverse_transform(np.array(forecast).reshape(-1,1))
print("Next 10 Predictions:", forecast.flatten())

import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

st.title("RNN/LSTM Time Series Forecasting")

data = np.array([110,125,133,146,158,172,187,196,210]).reshape(-1,1)

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

model.fit(X, y, epochs=300, verbose=0)

# SAVE THE MODEL
model.save("rnn_model.h5")


input_seq = scaled_data[-3:]
forecast = []

for _ in range(10):
    pred = model.predict(input_seq.reshape(1,3,1), verbose=0)
    forecast.append(pred[0,0])
    input_seq = np.append(input_seq[1:], pred).reshape(-1,1)

forecast = scaler.inverse_transform(np.array(forecast).reshape(-1,1))

st.write("Next 10 Forecasted Values:")
st.write(forecast.flatten())

