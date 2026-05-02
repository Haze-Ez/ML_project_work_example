import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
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

# ----------------------------------------------------------
# 2. Standardizálás
# ----------------------------------------------------------
scaler = StandardScaler()
#kiszámítja a train adatok átlagát és szórását, majd standardizálja is a train mátrixot
X_train_scaled = scaler.fit_transform(X_train)
#a test adatot ugyanazzal az átlaggal és szórással skálázza, amit a train-ből tanult
X_test_scaled = scaler.transform(X_test)

# ----------------------------------------------------------
# 3. Logistic Regression modell tanítása
# ----------------------------------------------------------
#Itt a LogisticRegression csak elkészíti a modellt, beállítja a paramétereket, de a modell még nem tanul semmit.
#Még nincsenek kiszámítva a súlyok (coef_, intercept_), ezek ilyenkor még nem is léteznek.
log_reg = LogisticRegression(
    max_iter=2000,
    #multi_class='multinomial',
    solver='lbfgs'
)
#lefut az iteratív optimalizáló (lbfgs)
# kiszámolja a modelparamétereket
# log_reg.coef_ → súlyok
# log_reg.intercept_ → bias
# elmenti a tanult modellt
# a modell készen áll a predikcióra (predict())
log_reg.fit(X_train_scaled, y_train)


# ----------------------------------------------------------
# 4. Kiértékelés
# ----------------------------------------------------------
# Kiszámítjuk, milyen olsztályba sorolja a tesztelési eseteket a betanított modell
y_pred = log_reg.predict(X_test_scaled)
#Az összes mintából hányat talált el helyesen a modell.
print("Accuracy:", accuracy_score(y_test, y_pred))
#Az összes jó és rossz döntést osztályonként.
print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
#precison, recall, f1-score
print("\nClassification report:\n", classification_report(y_test, y_pred))

# ----------------------------------------------------------
# 5. A jósló modell kiíratása
# ----------------------------------------------------------
coef_df = pd.DataFrame(log_reg.coef_, columns=[f"f{i}" for i in range(36)])
coef_df.index = [f"class_{c}" for c in np.unique(y_train)]

print("Koefficiensek táblázata:")
print(coef_df)

print("\nBias értékek:")
bias_df = pd.Series(log_reg.intercept_, index=coef_df.index)
print(bias_df)

# ----------------------------------------------------------
# 6. One-vs-all kipróbálása, hátha jobb lesz a 4-es osztályra
# ----------------------------------------------------------

log_reg_ovr = LogisticRegression(
    max_iter=2000,
    solver='lbfgs',
    multi_class='ovr'
)
log_reg_ovr.fit(X_train_scaled, y_train)
y_pred_ovr = log_reg_ovr.predict(X_test_scaled)

print("egy-vs-mind")
print(classification_report(y_test, y_pred_ovr))