import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import GridSearchCV

# ----------------------------------------------------------
# 1. Adat beolvasása fájlokból
# ----------------------------------------------------------
train_path = "input-data/sat.trn"
test_path  = "input-data/sat.tst"

col_names = [f"f{i}" for i in range(36)] + ["target"]

train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=col_names)
test_df  = pd.read_csv(test_path, sep=r"\s+", header=None, names=col_names)

X_train = train_df.iloc[:, :-1]
y_train = train_df.iloc[:, -1]

X_test = test_df.iloc[:, :-1]
y_test = test_df.iloc[:, -1]

# ----------------------------------------------------------
# 2. Standardizálás (MLP-hez kötelező)
# ----------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------------------------------------------------
# 3. Grid Search a legjobb MLP hiperparaméterekhez
# ----------------------------------------------------------

param_grid = {
    "hidden_layer_sizes": [
        (50,),       # 1 réteg, 50 neuron
        (100,),      # 1 réteg, 100 neuron
        (80, 40),    # 2 réteg
        (100, 50)
    ],
    "activation": ["relu", "tanh"],
    "solver": ["adam", "lbfgs"],
    "alpha": [0.0001, 0.001, 0.01],   # L2 regularizáció
    "learning_rate": ["constant", "adaptive"],
}

mlp = MLPClassifier(max_iter=300, random_state=42)

grid_search = GridSearchCV(
    mlp,
    param_grid,
    cv=3,               # cross-validation folds
    scoring="accuracy", # vagy lehet "f1_macro"
    n_jobs=-1,          # használja az összes CPU magot
    verbose=2
)

print("Grid search fut, ez eltarthat pár percig...")
grid_search.fit(X_train_scaled, y_train)

print("\nLegjobb paraméterek:")
print(grid_search.best_params_)

print("\nLegjobb CV pontosság:")
print(grid_search.best_score_)

# ----------------------------------------------------------
# 4. Kiértékelés a teszthalmazon a legjobb modellel
# ----------------------------------------------------------

best_mlp = grid_search.best_estimator_

y_pred = best_mlp.predict(X_test_scaled)

print("\nTest accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))
