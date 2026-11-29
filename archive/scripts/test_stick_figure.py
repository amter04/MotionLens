import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks

# 1) Charger la vidéo
video_path = "Stick Figures Walk Cycle Tutorial! (online-video-cutter.com).mp4"

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise ValueError("Impossible d'ouvrir la vidéo.")

fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"FPS : {fps}")
print(f"Nombre de frames : {frame_count}")
print(f"Durée : {frame_count / fps:.2f} secondes")


# Variables de stockage

correlations = []
times = []
x_positions = []

ret, prev_frame = cap.read()
if not ret:
    raise ValueError("Impossible de lire la première frame.")

prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

frame_idx = 1

# =========================
# 2) Parcours de la vidéo
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ---------------------------------
    # Étape A : Corrélation entre frames
    # ---------------------------------
    prev_flat = prev_gray.flatten().astype(np.float32)
    gray_flat = gray.flatten().astype(np.float32)

    # Corrélation normalisée
    corr = np.corrcoef(prev_flat, gray_flat)[0, 1]
    correlations.append(corr)

    # ---------------------------------
    # Étape B : Extraire un signal simple
    # Ici : centre horizontal des pixels noirs
    # dans la moitié basse de l'image
    # ---------------------------------
    h, w = gray.shape
    lower_half = gray[h // 2 :, :]

    # Seuillage : on suppose que le stick figure est sombre
    _, binary = cv2.threshold(lower_half, 100, 255, cv2.THRESH_BINARY_INV)

    ys, xs = np.where(binary > 0)

    if len(xs) > 0:
        x_mean = np.mean(xs)
    else:
        x_mean = np.nan

    x_positions.append(x_mean)
    times.append(frame_idx / fps)

    prev_gray = gray
    frame_idx += 1

cap.release()

# =========================
# 3) Nettoyage du signal
# =========================
x_positions = np.array(x_positions, dtype=np.float32)
times = np.array(times, dtype=np.float32)
correlations = np.array(correlations, dtype=np.float32)

# Remplacer les NaN par interpolation
valid = ~np.isnan(x_positions)
if np.sum(valid) < 5:
    raise ValueError("Pas assez de points détectés. Essaie de changer le seuil dans cv2.threshold.")

x_positions_interp = np.interp(np.arange(len(x_positions)), np.where(valid)[0], x_positions[valid])

# Lissage du signal
window = 11
if len(x_positions_interp) < window:
    window = len(x_positions_interp) if len(x_positions_interp) % 2 == 1 else len(x_positions_interp) - 1
if window < 5:
    window = 5

x_smooth = savgol_filter(x_positions_interp, window_length=window, polyorder=2)

# =========================
# 4) Calcul de la vitesse
# =========================
velocity = np.gradient(x_smooth, 1 / fps)

# =========================
# 5) Détection simple des beats
# Beat = changement de direction
# => zéros de la vitesse
# =========================
beat_indices = []

for i in range(1, len(velocity)):
    if velocity[i - 1] == 0:
        continue

    # changement de signe
    if (velocity[i - 1] < 0 and velocity[i] > 0) or (velocity[i - 1] > 0 and velocity[i] < 0):
        beat_indices.append(i)

beat_indices = np.array(beat_indices, dtype=int)

# Petit filtrage pour éviter trop de beats collés
filtered_beats = []
min_gap = int(fps * 0.2)  # au moins 0.2 s entre deux beats

for idx in beat_indices:
    if len(filtered_beats) == 0 or (idx - filtered_beats[-1]) > min_gap:
        filtered_beats.append(idx)

filtered_beats = np.array(filtered_beats, dtype=int)

print("Temps des beats détectés (s) :")
for b in filtered_beats:
    print(f"{times[b]:.2f}")

# =========================
# 6) Graphiques
# =========================
plt.figure(figsize=(10, 4))
plt.plot(times[:len(correlations)], correlations)
plt.xlabel("Temps (s)")
plt.ylabel("Corrélation")
plt.title("Étape 1 : Corrélation entre images successives")
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(times, x_smooth)
plt.xlabel("Temps (s)")
plt.ylabel("Position horizontale moyenne")
plt.title("Étape 2 : Signal de mouvement du squelette")
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(times, velocity, label="Vélocité")
plt.axhline(0, linestyle="--")

if len(filtered_beats) > 0:
    plt.scatter(times[filtered_beats], velocity[filtered_beats], label="Beats détectés")

plt.xlabel("Temps (s)")
plt.ylabel("Vitesse")
plt.title("Étape 3 : Vélocité et détection des beats")
plt.legend()
plt.grid(True)
plt.show()