
import pandas as pd
import numpy as np
from tkinter import *
from tkinter import messagebox
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

# ----------------------------------------------------------
# 1. LOAD CSV FILE
# ----------------------------------------------------------
try:
    df = pd.read_csv("crop_data.csv")
except FileNotFoundError:
    messagebox.showerror("Error", "crop_data.csv file not found!")
    exit()

# Label encoding
le_climate = LabelEncoder()
le_crop = LabelEncoder()

df["Climate"] = le_climate.fit_transform(df["Climate"])
df["Crop"] = le_crop.fit_transform(df["Crop"])

X = df.drop(["Yield", "Crop"], axis=1)
y_yield = df["Yield"]
y_crop = df["Crop"]

# ML models
model_yield = RandomForestRegressor(n_estimators=200, random_state=42)
model_yield.fit(X, y_yield)

model_crop = RandomForestRegressor(n_estimators=200, random_state=42)
model_crop.fit(X, y_crop)

# ----------------------------------------------------------
# 2. Tkinter Window
# ----------------------------------------------------------
root = Tk()
root.title("🌾 Crop Yield Prediction System")
root.geometry("900x700")
root.config(bg="#e8f5e9")

# ----------------------------------------------------------
# WELCOME PAGE
# ----------------------------------------------------------
def open_prediction_page():
    welcome_frame.pack_forget()
    prediction_frame.pack(fill="both", expand=True)

welcome_frame = Frame(root, bg="#e8f5e9")
welcome_frame.pack(fill="both", expand=True)

Label(
    welcome_frame,
    text="🌾 Welcome to Crop Yield Prediction 🌾",
    font=("Arial", 28, "bold"),
    fg="#1b5e20",
    bg="#e8f5e9"
).pack(pady=40)

try:
    img = PhotoImage(file="welcome.jpg")
    Label(welcome_frame, image=img, bg="#e8f5e9").pack()
except:
    Label(welcome_frame, text="(Place welcome.jpg in the folder)", fg="red", bg="#e8f5e9").pack()

Button(
    welcome_frame,
    text="Start Prediction",
    font=("Arial", 20, "bold"),
    bg="#43a047",
    fg="white",
    width=20,
    relief="flat",
    command=open_prediction_page
).pack(pady=40)


# ----------------------------------------------------------
# PREDICTION PAGE
# ----------------------------------------------------------
prediction_frame = Frame(root, bg="#f1f8e9")

Label(
    prediction_frame,
    text="Enter Crop Input Details",
    font=("Arial", 26, "bold"),
    fg="#2e7d32",
    bg="#f1f8e9"
).pack(pady=30)

form_frame = Frame(prediction_frame, bg="#f1f8e9")
form_frame.pack()

labels = [
    "Soil Moisture",
    "Rainfall",
    "Temperature",
    "Climate",
    "Nitrogen (N)",
    "Phosphorus (P)",
    "Potassium (K)"
]

entries = []

# Form input fields
for text in labels:
    row = Frame(form_frame, bg="#f1f8e9")
    row.pack(pady=12)

    Label(
        row,
        text=text,
        font=("Arial", 16),
        width=20,
        anchor="w",
        bg="#f1f8e9"
    ).pack(side=LEFT, padx=10)

    # Dropdown for Climate
    if text == "Climate":
        climate_var = StringVar()
        climate_var.set("Sunny")
        dropdown = OptionMenu(row, climate_var, "Sunny", "Rainy", "Cloudy")
        dropdown.config(font=("Arial", 14), width=12)
        dropdown.pack(side=LEFT)
        entries.append(climate_var)
    else:
        entry = Entry(row, font=("Arial", 16), width=15)
        entry.pack(side=LEFT)
        entries.append(entry)


# ----------------------------------------------------------
# PREDICT FUNCTION (FIXED VERSION)
# ----------------------------------------------------------
def predict_crop():
    try:
        # Read values
        soil = entries[0].get().strip()
        rain = entries[1].get().strip()
        temp = entries[2].get().strip()
        climate = entries[3].get()
        N = entries[4].get().strip()
        P = entries[5].get().strip()
        K = entries[6].get().strip()

        # Check empty values
        if soil == "" or rain == "" or temp == "" or N == "" or P == "" or K == "":
            messagebox.showerror("Error", "❌ All numeric fields must be filled!")
            return

        # Convert to numbers with validation
        try:
            soil = float(soil)
            rain = float(rain)
            temp = float(temp)
            N = float(N)
            P = float(P)
            K = float(K)
        except ValueError:
            messagebox.showerror("Error", "❌ Please enter only valid numeric values!")
            return

        # Validate ranges (optional but recommended)
        if not (0 <= soil <= 100):
            messagebox.showerror("Error", "❌ Soil Moisture must be between 0-100!")
            return
        if rain < 0:
            messagebox.showerror("Error", "❌ Rainfall cannot be negative!")
            return
        if not (-10 <= temp <= 50):
            messagebox.showerror("Error", "❌ Temperature should be between -10°C to 50°C!")
            return
        if N < 0 or P < 0 or K < 0:
            messagebox.showerror("Error", "❌ Nutrient values cannot be negative!")
            return

        # Encode climate
        climate_encoded = le_climate.transform([climate])[0]

        # Model Input
        new_data = [[soil, rain, temp, climate_encoded, N, P, K]]

        # Predictions
        predicted_yield = model_yield.predict(new_data)[0]
        crop_idx = int(round(model_crop.predict(new_data)[0]))
        crop_name = le_crop.inverse_transform([crop_idx])[0]

        # Save result back to CSV (using concat instead of append)
        save_row = {
            "SoilMoisture": soil,
            "Rainfall": rain,
            "Temperature": temp,
            "Climate": climate,
            "N": N,
            "P": P,
            "K": K,
            "Crop": crop_name,
            "Yield": predicted_yield
        }

        df2 = pd.read_csv("crop_data.csv")
        new_df = pd.DataFrame([save_row])
        df2 = pd.concat([df2, new_df], ignore_index=True)
        df2.to_csv("crop_data.csv", index=False)

        # Output box
        messagebox.showinfo(
            "Prediction Complete",
            f"🌾 Predicted Yield: {predicted_yield:.2f} tons/hectare\n"
            f"🌱 Best Crop to Grow: {crop_name}\n\n"
            
        )

    except Exception as e:
        messagebox.showerror("Error", f"An error occurred: {str(e)}")


# ----------------------------------------------------------
# BUTTONS
# ----------------------------------------------------------
Button(
    prediction_frame,
    text="Predict Crop & Yield",
    font=("Arial", 20, "bold"),
    bg="#1e88e5",
    fg="white",
    width=22,
    command=predict_crop,
    relief="flat"
).pack(pady=40)


def go_back():
    prediction_frame.pack_forget()
    welcome_frame.pack(fill="both", expand=True)
    
    # Clear all input fields when going back
    for entry in entries:
        if isinstance(entry, Entry):
            entry.delete(0, END)
        elif isinstance(entry, StringVar):
            entry.set("Sunny")

Button(
    prediction_frame,
    text="Back",
    font=("Arial", 16),
    bg="#757575",
    fg="white",
    width=10,
    command=go_back
).pack(pady=10)

root.mainloop()