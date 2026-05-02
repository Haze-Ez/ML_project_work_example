from ucimlrepo import fetch_ucirepo

# fetch dataset
statlog_landsat_satellite = fetch_ucirepo(id=146)

# data (as pandas dataframes)
X = statlog_landsat_satellite.data.features
y = statlog_landsat_satellite.data.targets

# metadata
print(statlog_landsat_satellite.metadata)

# variable information
print(statlog_landsat_satellite.variables)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Korrelációs mátrix
corr_matrix = X.corr()
print(pd.DataFrame(corr_matrix).round(3).to_string(max_rows=36, max_cols=36, float_format="{:0.4f}".format))

# 2. Hőtérkép rajzolása
plt.figure(figsize=(12,10))
sns.heatmap(
    corr_matrix,
    cmap="coolwarm",
    annot=False,
    square=True,
    cbar_kws={"shrink": 0.7}
)

plt.title("Oszlop–oszlop korrelációs hőtérkép (Landsat 36 feature)")
plt.tight_layout()

# >>> Itt a kulcs: fájlba mentés <<<
plt.savefig("correlation_heatmap.png", dpi=300)
plt.show()
# Biztonságos lezárás
plt.close()

print("A hőtérkép elkészült: correlation_heatmap.png")
