import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

nama_csv = "7 KOTA 3 PARAMETER .csv"

try:
    df = pd.read_csv(nama_csv, skiprows=3)
    if "temperature_2m (°C)" not in df.columns and "temperature_2m" not in df.columns:
        df = pd.read_csv(nama_csv)
except Exception:
    df = pd.read_csv(nama_csv)

df = df.rename(columns={
    "temperature_2m (°C)": "temperature_2m",
    "relative_humidity_2m (%)": "relative_humidity_2m",
    "vapour_pressure_deficit (kPa)": "vapour_pressure_deficit",
})

fitur = ["temperature_2m", "relative_humidity_2m", "vapour_pressure_deficit"]
data = df[fitur].apply(pd.to_numeric, errors="coerce").dropna().copy()

def buat_label(row):
    vpd = row["vapour_pressure_deficit"]
    t = row["temperature_2m"]
    rh = row["relative_humidity_2m"]
    if vpd >= 1.8 or (t >= 34 and rh <= 55):
        return 2
    elif vpd >= 0.9 or (t >= 30 and rh <= 70):
        return 1
    return 0

y = data.apply(buat_label, axis=1)
X = data[fitur]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

akurasi = round(float(accuracy_score(y_test, model.predict(X_test))), 4)

tree = model.tree_

def ekspor_node(node):
    if tree.feature[node] != -2:
        return {
            "f": fitur[tree.feature[node]],
            "t": round(float(tree.threshold[node]), 6),
            "l": ekspor_node(tree.children_left[node]),
            "r": ekspor_node(tree.children_right[node]),
        }
    return {"c": int(tree.value[node][0].argmax())}

payload = {
    "akurasi": akurasi,
    "jumlah_data": int(len(data)),
    "pohon": ekspor_node(0),
}

with open("model_karhutla.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)

print(f"Selesai! Akurasi: {akurasi} | Total data: {len(data)} | Tersimpan di model_karhutla.json")