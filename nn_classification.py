from sklearn.neural_network import MLPClassifier
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ----------------------------------------------------------
# 1. Adat beolvasása a fájlokból
# ----------------------------------------------------------
train_path = "input-data/sat.trn"
test_path  = "input-data/sat.tst"

# Mindkét fájl 36 feature + 1 target integer soronként
col_names = [f"f{i}" for i in range(36)] + ["target"]

# itt olvassuk be
train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=col_names)
test_df  = pd.read_csv(test_path,  sep=r"\s+", header=None, names=col_names)

X_train = train_df.iloc[:, :-1]
y_train = train_df.iloc[:, -1]

X_test = test_df.iloc[:, :-1]
y_test = test_df.iloc[:, -1]



# skálázás
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# neuronháló többréteges, feed-forward
mlp = MLPClassifier(
    hidden_layer_sizes=(80, 40),   # 2 rejtett réteg
    activation='relu',             # ReLU aktiváció
    solver='adam',                 # Adam optimalizáló
    max_iter=300,                  # iterációk száma
    random_state=42
)

mlp.fit(X_train_scaled, y_train)

# előrejelzés
y_pred = mlp.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))
