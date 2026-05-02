import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------
# 1. Adat beolvasása
# ----------------------------------------------------------
train_path = "input-data/sat.trn"
test_path  = "input-data/sat.tst"

col_names = [f"f{i}" for i in range(36)] + ["target"]

train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=col_names)
test_df  = pd.read_csv(test_path,  sep=r"\s+", header=None, names=col_names)

# egyesített adat
df = pd.concat([train_df, test_df], ignore_index=True)

# ----------------------------------------------------------
# 2. Alapstatisztikák mind a 36 attribútumra
# ----------------------------------------------------------
print("\n--- Alapstatisztikák (mind a 36 attribútum) ---\n")
stats_all = df.iloc[:, :-1].describe()
print(stats_all)

# ----------------------------------------------------------
# 3. Eloszlások: sűrűségdiagramok 4×9-es rácsban
# ----------------------------------------------------------
plt.figure(figsize=(20, 16))
for i in range(36):
    plt.subplot(5, 8, i + 1)
    sns.kdeplot(df[f"f{i}"], fill=True)
    plt.title(f"f{i}", fontsize=8)
    plt.xticks(fontsize=6)
    plt.yticks(fontsize=6)

plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# 4. Boxplot mind a 36 attribútumra (6×6 rács)
# ----------------------------------------------------------
plt.figure(figsize=(20, 16))
for i in range(36):
    plt.subplot(6, 6, i + 1)
    sns.boxplot(y=df[f"f{i}"])
    plt.title(f"f{i}", fontsize=8)
    plt.xticks([])
    plt.yticks(fontsize=6)

plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# 5. Osztályarányok
# ----------------------------------------------------------
print("\n--- Osztályarányok ---\n")
print(df["target"].value_counts().sort_index())

print("\n--- Osztályarányok (normalizált) ---\n")
print(df["target"].value_counts(normalize=True).sort_index())

plt.figure(figsize=(6,4))
df["target"].value_counts().sort_index().plot(kind="bar")
plt.title("Osztályarányok")
plt.xlabel("Osztály")
plt.ylabel("Darabszám")
plt.tight_layout()
plt.show()
