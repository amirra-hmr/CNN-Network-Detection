import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# ============================================================
# CHARGEMENT
# ============================================================

df = pd.read_csv(r'C:\Users\Miraa\Desktop\CNN YKHLEF\dataset_clean.csv')
print(f"✅ Dataset chargé : {df.shape}")

# ============================================================
# SÉPARATION FEATURES / LABEL
# ============================================================

X = df.drop(columns=['Label']).values  # features numériques
y = df['Label'].values                  # labels

print(f"\n📊 Features : {X.shape}")
print(f"📋 Labels   : {np.unique(y)}")

# ============================================================
# NORMALISATION (valeurs entre 0 et 1)
# ============================================================

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
print(f"\n✅ Normalisation terminée")
print(f"   Min : {X_scaled.min():.2f}  |  Max : {X_scaled.max():.2f}")

# ============================================================
# ENCODAGE DES LABELS
# ============================================================

le = LabelEncoder()
y_encoded = le.fit_transform(y)

print(f"\n✅ Encodage des labels :")
for i, cls in enumerate(le.classes_):
    print(f"   {cls} → {i}")

# ============================================================
# CONVERSION EN IMAGES 28x28
# ============================================================

# On a 74 features → on pad jusqu'à 784 (28x28)
IMG_SIZE = 28
TARGET_FEATURES = IMG_SIZE * IMG_SIZE  # 784

# Padding avec des zéros pour atteindre 784
n_features = X_scaled.shape[1]
print(f"\n📐 Features actuelles : {n_features}")
print(f"📐 Features cibles    : {TARGET_FEATURES}")
print(f"📐 Padding ajouté     : {TARGET_FEATURES - n_features}")

X_padded = np.pad(X_scaled, 
                  ((0, 0), (0, TARGET_FEATURES - n_features)), 
                  mode='constant', 
                  constant_values=0)

print(f"\n✅ Shape après padding : {X_padded.shape}")

# Reshape en images 28x28
X_images = X_padded.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
print(f"✅ Shape images        : {X_images.shape}")
print(f"   → {X_images.shape[0]} images de {IMG_SIZE}x{IMG_SIZE} pixels")

# ============================================================
# VISUALISATION - voir à quoi ressemblent les images
# ============================================================

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
fig.suptitle('Aperçu des flux réseau convertis en images', fontsize=14)

# 5 images BENIGN
benign_idx = np.where(y_encoded == 0)[0][:5]
for i, idx in enumerate(benign_idx):
    axes[0, i].imshow(X_images[idx].reshape(IMG_SIZE, IMG_SIZE), 
                      cmap='gray', vmin=0, vmax=1)
    axes[0, i].set_title('BENIGN', color='green', fontsize=10)
    axes[0, i].axis('off')

# 5 images DDoS
ddos_idx = np.where(y_encoded == 1)[0][:5]
for i, idx in enumerate(ddos_idx):
    axes[1, i].imshow(X_images[idx].reshape(IMG_SIZE, IMG_SIZE), 
                      cmap='gray', vmin=0, vmax=1)
    axes[1, i].set_title('DDoS', color='red', fontsize=10)
    axes[1, i].axis('off')

plt.tight_layout()
plt.savefig(r'C:\Users\Miraa\Desktop\CNN YKHLEF\apercu_images.png', dpi=150)
plt.show()
print(f"\n✅ Visualisation sauvegardée !")

# ============================================================
# SAUVEGARDE
# ============================================================

np.save(r'C:\Users\Miraa\Desktop\CNN YKHLEF\X_images.npy', X_images)
np.save(r'C:\Users\Miraa\Desktop\CNN YKHLEF\y_labels.npy', y_encoded)

print(f"\n💾 X_images.npy sauvegardé : {X_images.shape}")
print(f"💾 y_labels.npy sauvegardé : {y_encoded.shape}")
print(f"\n🎉 Étape 3 terminée !")