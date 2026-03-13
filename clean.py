import pandas as pd
import numpy as np

# ============================================================
# CHARGEMENT
# ============================================================

df = pd.read_csv(r'C:\Users\Miraa\Desktop\MachineLearningCSV\MachineLearningCVE\Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv', 
                 low_memory=False)
df.columns = df.columns.str.strip()

print(f"✅ Shape brut : {df.shape}")
print(f"\n📋 Distribution des classes :")
print(df['Label'].value_counts())

# ============================================================
# NETTOYAGE
# ============================================================

# 1. Supprimer colonnes inutiles
cols_to_drop = ['Flow ID', 'Source IP', 'Destination IP',
                'Source Port', 'Timestamp']
df.drop(columns=cols_to_drop, errors='ignore', inplace=True)
print(f"\n🗑️  Colonnes supprimées")

# 2. Remplacer infinis par NaN
inf_count = np.isinf(df.select_dtypes(include=np.number)).sum().sum()
print(f"♾️  Valeurs infinies : {inf_count}")
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# 3. Supprimer lignes NaN
nan_count = df.isna().sum().sum()
print(f"❓ Valeurs NaN : {nan_count}")
df.dropna(inplace=True)

# 4. Supprimer doublons
dup_count = df.duplicated().sum()
print(f"👯 Doublons : {dup_count}")
df.drop_duplicates(inplace=True)

print(f"\n✅ Shape après nettoyage : {df.shape}")
print(f"\n📋 Classes après nettoyage :")
print(df['Label'].value_counts())

# ============================================================
# SAUVEGARDE
# ============================================================


df.to_csv(r'C:\Users\Miraa\Desktop\CNN YKHLEF\dataset_clean.csv', index=False)
print(f"\n💾 Sauvegardé !")