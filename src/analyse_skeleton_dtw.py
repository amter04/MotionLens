"""
analyse_skeleton_dtw.py
═══════════════════════════════════════════════════════════════════════
Analyse du mouvement par squelette + DTW

  1. MediaPipe BlazePose  → 33 landmarks corporels par frame
                           → signal de position (hauteur de landmark)
                           → angles articulaires

  2. DTW fenêtre glissante → reconnaissance de répétitions
                           → robuste aux variations de rythme

Usage
─────
  python analyse_skeleton_dtw.py VIDEO [options]

  python analyse_skeleton_dtw.py curl.mp4
  python analyse_skeleton_dtw.py squat.mp4 --landmark RIGHT_WRIST --joint coude_droit
  python analyse_skeleton_dtw.py run.mp4   --landmark LEFT_ANKLE  --ref-frames 0 45

Options
───────
  --landmark      Landmark MediaPipe pour le signal de hauteur
                  (défaut : RIGHT_WRIST)
                  Valeurs disponibles : poignet / cheville / épaule / hanche
                  → RIGHT_WRIST  LEFT_WRIST
                  → RIGHT_ANKLE  LEFT_ANKLE
                  → RIGHT_SHOULDER LEFT_SHOULDER
                  → RIGHT_HIP    LEFT_HIP  etc.

  --joint         Angle articulaire à calculer
                  (défaut : coude_droit)
                  Valeurs : coude_droit coude_gauche
                            genou_droit genou_gauche
                            epaule_droite epaule_gauche
                            hanche_droite hanche_gauche

  --ref-frames    Indices de début et fin du motif de référence
                  (défaut : auto — première répétition détectée)
                  Exemple : --ref-frames 0 45

  --dtw-radius    Rayon de la bande de Sakoe-Chiba (défaut : 0.3 = 30%)
                  Contrôle la tolérance rythmique du DTW

  --signal        Signal utilisé pour le DTW
                  height : hauteur du landmark (défaut — bon pour squats, jumping jacks)
                  angle  : angle articulaire du joint (meilleur pour curls, presses)
                  auto   : choisit automatiquement selon la variance des deux signaux

  --output-dir    Dossier de sortie (défaut : outputs_skeleton/)

  --no-video      Ne génère pas la vidéo annotée (plus rapide)

Sorties
───────
  skeleton_signal.csv         signal de hauteur + angle par frame
  skeleton_dtw_matches.csv    répétitions détectées (start, end, score DTW)
  skeleton_plot.png           graphique récapitulatif
  skeleton_annotated.mp4      vidéo avec squelette + compteur (si --no-video absent)

Dépendances
───────────
  pip install mediapipe opencv-python numpy matplotlib scipy pandas fastdtw
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# ── MediaPipe ───────────────────────────────────────────────────────────
try:
    import mediapipe as mp
except ImportError:
    sys.exit("❌  mediapipe non installé — pip install mediapipe")

# ── FastDTW (DTW en O(N) au lieu de O(N²)) ─────────────────────────────
try:
    from fastdtw import fastdtw
    from scipy.spatial.distance import euclidean as _euclidean
    HAS_FASTDTW = True
except ImportError:
    HAS_FASTDTW = False
    # Fallback : DTW naïf O(N²) embarqué ci-dessous


# ════════════════════════════════════════════════════════════════════════
# Constantes MediaPipe
# ════════════════════════════════════════════════════════════════════════

mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

# Mapping nom lisible → PoseLandmark
LANDMARK_MAP = {
    "NOSE"             : mp_pose.PoseLandmark.NOSE,
    "LEFT_SHOULDER"    : mp_pose.PoseLandmark.LEFT_SHOULDER,
    "RIGHT_SHOULDER"   : mp_pose.PoseLandmark.RIGHT_SHOULDER,
    "LEFT_ELBOW"       : mp_pose.PoseLandmark.LEFT_ELBOW,
    "RIGHT_ELBOW"      : mp_pose.PoseLandmark.RIGHT_ELBOW,
    "LEFT_WRIST"       : mp_pose.PoseLandmark.LEFT_WRIST,
    "RIGHT_WRIST"      : mp_pose.PoseLandmark.RIGHT_WRIST,
    "LEFT_HIP"         : mp_pose.PoseLandmark.LEFT_HIP,
    "RIGHT_HIP"        : mp_pose.PoseLandmark.RIGHT_HIP,
    "LEFT_KNEE"        : mp_pose.PoseLandmark.LEFT_KNEE,
    "RIGHT_KNEE"       : mp_pose.PoseLandmark.RIGHT_KNEE,
    "LEFT_ANKLE"       : mp_pose.PoseLandmark.LEFT_ANKLE,
    "RIGHT_ANKLE"      : mp_pose.PoseLandmark.RIGHT_ANKLE,
    "LEFT_HEEL"        : mp_pose.PoseLandmark.LEFT_HEEL,
    "RIGHT_HEEL"       : mp_pose.PoseLandmark.RIGHT_HEEL,
    "LEFT_FOOT_INDEX"  : mp_pose.PoseLandmark.LEFT_FOOT_INDEX,
    "RIGHT_FOOT_INDEX" : mp_pose.PoseLandmark.RIGHT_FOOT_INDEX,
}

# Angles articulaires prédéfinis : (segment_proximal, sommet, segment_distal)
JOINT_TRIPLETS = {
    "coude_droit"   : ("RIGHT_SHOULDER", "RIGHT_ELBOW",  "RIGHT_WRIST"),
    "coude_gauche"  : ("LEFT_SHOULDER",  "LEFT_ELBOW",   "LEFT_WRIST"),
    "genou_droit"   : ("RIGHT_HIP",      "RIGHT_KNEE",   "RIGHT_ANKLE"),
    "genou_gauche"  : ("LEFT_HIP",       "LEFT_KNEE",    "LEFT_ANKLE"),
    "epaule_droite" : ("RIGHT_HIP",      "RIGHT_SHOULDER","RIGHT_ELBOW"),
    "epaule_gauche" : ("LEFT_HIP",       "LEFT_SHOULDER", "LEFT_ELBOW"),
    "hanche_droite" : ("RIGHT_SHOULDER", "RIGHT_HIP",    "RIGHT_KNEE"),
    "hanche_gauche" : ("LEFT_SHOULDER",  "LEFT_HIP",     "LEFT_KNEE"),
}


# ════════════════════════════════════════════════════════════════════════
# Utilitaires géométriques
# ════════════════════════════════════════════════════════════════════════

def angle_between(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle en degrés au sommet b formé par les segments b→a et b→c."""
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def landmark_to_xy(lm, w: int, h: int) -> np.ndarray:
    """Convertit un landmark MediaPipe en coordonnées pixels (x, y)."""
    return np.array([lm.x * w, lm.y * h])


def landmark_height_normalized(lm) -> float:
    """
    Retourne la coordonnée y normalisée [0, 1].
    En MediaPipe y=0 est en haut → on inverse pour que
    haut de l'image = valeur élevée (plus intuitif pour un signal de hauteur).
    """
    return 1.0 - lm.y


# ════════════════════════════════════════════════════════════════════════
# DTW fenêtre glissante
# ════════════════════════════════════════════════════════════════════════

def dtw_distance_naive(s1: np.ndarray, s2: np.ndarray, radius: float = 0.3) -> float:
    """
    DTW naïf avec bande de Sakoe-Chiba.
    Fallback si fastdtw n'est pas installé.
    """
    n, m = len(s1), len(s2)
    band = max(1, int(radius * max(n, m)))
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        j_lo = max(1, i - band)
        j_hi = min(m, i + band)
        for j in range(j_lo, j_hi + 1):
            d = abs(s1[i - 1] - s2[j - 1])
            cost[i, j] = d + min(cost[i-1, j], cost[i, j-1], cost[i-1, j-1])
    return float(cost[n, m])


def dtw_distance(s1: np.ndarray, s2: np.ndarray, radius: float = 0.3) -> float:
    """DTW normalisé par la longueur du motif (scores comparables entre patterns)."""
    if HAS_FASTDTW:
        dist, _ = fastdtw(s1.reshape(-1, 1), s2.reshape(-1, 1), dist=_euclidean)
        return dist / len(s2)
    else:
        return dtw_distance_naive(s1, s2, radius) / len(s2)


def sliding_dtw(signal: np.ndarray,
                pattern: np.ndarray,
                radius: float = 0.3,
                step: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Applique le DTW entre `pattern` et chaque fenêtre de `signal`.

    La fenêtre est centrée sur chaque position et a la même longueur que le motif.
    On autorise une plage de [50%, 150%] de la longueur du motif pour couvrir
    les variations de rythme.

    Retourne :
      centers  : indices des centres de fenêtre
      scores   : distance DTW normalisée (plus petit = meilleure correspondance)
    """
    pat_len = len(pattern)
    win_min = max(4, int(pat_len * 0.5))
    win_max = int(pat_len * 1.5)

    centers = []
    scores  = []

    i = 0
    while i + win_min <= len(signal):
        best_score = np.inf
        for wl in range(win_min, min(win_max, len(signal) - i) + 1, max(1, pat_len // 10)):
            window = signal[i: i + wl]
            s = dtw_distance(window, pattern, radius)
            if s < best_score:
                best_score = s
        centers.append(i + win_min // 2)
        scores.append(best_score)
        i += step

    return np.array(centers), np.array(scores, dtype=np.float32)


# ════════════════════════════════════════════════════════════════════════
# Sélection interactive de la plage temporelle (ROI)
# ════════════════════════════════════════════════════════════════════════

def select_time_roi_interactive(signal: np.ndarray, fps: float,
                                 window_title: str = "Sélection ROI temporelle") -> tuple[int, int]:
    """
    Affiche le signal dans une fenêtre OpenCV.
    L'utilisateur clique-glisse pour sélectionner la plage de frames à analyser.
    Retourne (start_frame, end_frame).

    Contrôles :
      Clic gauche + glisser  → sélectionner la plage
      ENTRÉE ou ESPACE       → valider
      R                      → réinitialiser (toute la vidéo)
      Q ou ESC               → quitter sans sélection (prend tout)
    """
    W, H = 900, 260
    MARGIN_L, MARGIN_R = 50, 20
    MARGIN_T, MARGIN_B = 30, 50
    plot_w = W - MARGIN_L - MARGIN_R
    plot_h = H - MARGIN_T - MARGIN_B

    N = len(signal)
    sig_min, sig_max = signal.min(), signal.max()
    sig_range = sig_max - sig_min + 1e-8

    state = {"dragging": False, "x0": None, "x1": None,
             "sel_start": 0, "sel_end": N - 1, "confirmed": False}

    def frame_to_px(f):
        return MARGIN_L + int(f / N * plot_w)

    def px_to_frame(px):
        return int(np.clip((px - MARGIN_L) / plot_w * N, 0, N - 1))

    def sig_to_py(v):
        return MARGIN_T + plot_h - int((v - sig_min) / sig_range * plot_h)

    def draw(img):
        img[:] = (18, 18, 28)
        # Fond zone plot
        cv2.rectangle(img, (MARGIN_L, MARGIN_T),
                      (MARGIN_L + plot_w, MARGIN_T + plot_h), (28, 28, 40), -1)
        # Grille horizontale
        for frac in [0.25, 0.5, 0.75]:
            gy = MARGIN_T + int(plot_h * (1 - frac))
            cv2.line(img, (MARGIN_L, gy), (MARGIN_L + plot_w, gy), (40, 40, 55), 1)
        # Sélection
        sx0 = frame_to_px(state["sel_start"])
        sx1 = frame_to_px(state["sel_end"])
        sel_overlay = img.copy()
        cv2.rectangle(sel_overlay, (sx0, MARGIN_T), (sx1, MARGIN_T + plot_h),
                      (30, 80, 30), -1)
        cv2.addWeighted(sel_overlay, 0.35, img, 0.65, 0, img)
        cv2.line(img, (sx0, MARGIN_T), (sx0, MARGIN_T + plot_h), (0, 200, 80), 2)
        cv2.line(img, (sx1, MARGIN_T), (sx1, MARGIN_T + plot_h), (0, 200, 80), 2)
        # Signal
        pts = [(frame_to_px(i), sig_to_py(signal[i])) for i in range(0, N, max(1, N // plot_w))]
        for k in range(1, len(pts)):
            cv2.line(img, pts[k-1], pts[k], (80, 160, 220), 1)
        # Axes labels
        cv2.putText(img, "0s", (MARGIN_L, H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 120), 1)
        cv2.putText(img, f"{N/fps:.1f}s", (MARGIN_L + plot_w - 30, H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 120), 1)
        t0 = state["sel_start"] / fps
        t1 = state["sel_end"] / fps
        cv2.putText(img,
                    f"Selection : {t0:.2f}s → {t1:.2f}s  ({state['sel_end']-state['sel_start']} frames)",
                    (MARGIN_L, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 210, 100), 1)
        cv2.putText(img, "Clique-glisse = sélectionner  |  ENTREE = valider  |  R = tout  |  Q = annuler",
                    (MARGIN_L, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 100), 1)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["dragging"] = True
            state["x0"] = x
            state["x1"] = x
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            state["x1"] = x
            a = px_to_frame(min(state["x0"], state["x1"]))
            b = px_to_frame(max(state["x0"], state["x1"]))
            state["sel_start"] = a
            state["sel_end"]   = b
        elif event == cv2.EVENT_LBUTTONUP:
            state["dragging"] = False
            a = px_to_frame(min(state["x0"], state["x1"]))
            b = px_to_frame(max(state["x0"], state["x1"]))
            if b - a < 5:   # clic simple → reset
                state["sel_start"] = 0
                state["sel_end"]   = N - 1
            else:
                state["sel_start"] = a
                state["sel_end"]   = b

    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_title, W, H)
    cv2.setMouseCallback(window_title, on_mouse)

    img = np.zeros((H, W, 3), dtype=np.uint8)
    print(f"\n  ┌─────────────────────────────────────────────────────┐")
    print(f"  │  Fenêtre de sélection ROI temporelle                │")
    print(f"  │  Clique-glisse sur le signal pour choisir la plage  │")
    print(f"  │  ENTRÉE pour valider — R pour tout sélectionner     │")
    print(f"  └─────────────────────────────────────────────────────┘\n")

    while True:
        draw(img)
        cv2.imshow(window_title, img)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32):   # ENTRÉE ou ESPACE
            state["confirmed"] = True
            break
        elif key == ord('r') or key == ord('R'):
            state["sel_start"] = 0
            state["sel_end"]   = N - 1
        elif key in (27, ord('q'), ord('Q')):
            break

    cv2.destroyWindow(window_title)
    s, e = state["sel_start"], state["sel_end"]
    print(f"  ROI sélectionnée : frames [{s} → {e}]  ({(e-s)/fps:.2f}s)")
    return s, e


# ════════════════════════════════════════════════════════════════════════
# Comptage direct de pics (remplace le DTW glissant pour les mouvements rapides)
# ════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════
# DTW cycle-à-cycle (remplace le DTW glissant)
# ════════════════════════════════════════════════════════════════════════

def dtw_cycle_by_cycle(signal: np.ndarray,
                        pattern: np.ndarray,
                        fps: float,
                        roi_start: int,
                        roi_end: int,
                        radius: float = 0.3,
                        min_rep_duration: float = 0.3,
                        dtw_threshold: float = 0.5) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """
    DTW cycle-à-cycle :
      1. Détecte les creux du signal dans la ROI (séparateurs naturels entre cycles)
      2. Découpe le signal en cycles [creux_i → creux_i+1]
      3. Calcule le score DTW(cycle, pattern) pour chaque cycle
      4. Valide les cycles dont le score < threshold

    Retourne :
      repetitions : liste de dicts {center, start, end, dtw_score}
      dtw_centers : indices frame des centres de chaque cycle évalué
      dtw_scores  : score DTW normalisé pour chaque cycle (dense, pour le graphe)
    """
    from scipy.signal import find_peaks

    seg    = signal[roi_start:roi_end]
    seg_sm = savgol_filter(seg, min(15, (len(seg)//4)*2+1 or 3), 2)

    min_dist = max(3, int(fps * min_rep_duration * 0.5))

    # Creux = séparateurs entre cycles (bas du mouvement = bras tendu)
    troughs, _ = find_peaks(-seg_sm, distance=min_dist,
                             prominence=0.03 * (seg_sm.max() - seg_sm.min() + 1e-8))

    # Si pas assez de creux, fallback sur les pics
    if len(troughs) < 2:
        troughs, _ = find_peaks(seg_sm, distance=min_dist,
                                 prominence=0.03 * (seg_sm.max() - seg_sm.min() + 1e-8))

    # Ajouter les bornes de la ROI
    boundaries = np.concatenate([[0], troughs, [len(seg) - 1]])
    boundaries = np.unique(boundaries)

    # Score DTW par cycle
    all_centers = []
    all_scores  = []
    repetitions = []

    for k in range(len(boundaries) - 1):
        s, e = int(boundaries[k]), int(boundaries[k + 1])
        if e - s < max(3, int(fps * min_rep_duration * 0.4)):
            continue
        cycle = seg_sm[s:e]
        score = dtw_distance(cycle, pattern, radius)
        center_abs = roi_start + (s + e) // 2
        all_centers.append(center_abs)
        all_scores.append(score)

        if score < dtw_threshold:
            repetitions.append({
                "center"    : center_abs,
                "start"     : roi_start + s,
                "end"       : roi_start + e,
                "dtw_score" : score,
            })

    # Signal dense de scores pour le graphe (interpolé sur toutes les frames)
    if len(all_centers) >= 2:
        from scipy.interpolate import interp1d
        f_interp = interp1d(all_centers, all_scores,
                            kind="linear", fill_value="extrapolate",
                            bounds_error=False)
        dense_x = np.arange(len(signal))
        dense_scores = np.clip(f_interp(dense_x).astype(np.float32), 0, None)
    elif len(all_centers) == 1:
        dense_scores = np.full(len(signal), all_scores[0], dtype=np.float32)
    else:
        dense_scores = np.zeros(len(signal), dtype=np.float32)

    dtw_centers = np.array(all_centers, dtype=np.int32)
    dtw_scores  = dense_scores

    return repetitions, dtw_centers, dtw_scores


# ════════════════════════════════════════════════════════════════════════
# Extraction du squelette
# ════════════════════════════════════════════════════════════════════════

def extract_skeleton(video_path: str,
                     landmark_name: str,
                     joint_name: str,
                     frame_w: int = 640,
                     frame_h: int = 360) -> tuple[list, list, list, float, int]:
    """
    Passe BlazePose sur toute la vidéo.

    Retourne :
      heights      : hauteur normalisée du landmark cible par frame
      angles       : angle articulaire du joint cible par frame
      frames_bgr   : frames redimensionnées (pour la vidéo annotée)
      fps          : FPS de la vidéo
      total_frames : nombre total de frames
    """
    lm_id    = LANDMARK_MAP[landmark_name]
    triplet  = JOINT_TRIPLETS[joint_name]

    cap = cv2.VideoCapture(video_path)
    assert cap.isOpened(), f"Impossible d'ouvrir : {video_path}"

    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    heights    = []
    angles     = []
    frames_bgr = []

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,          # 0=lite, 1=full, 2=heavy
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    print(f"  Extraction BlazePose sur {total_frames} frames…")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (frame_w, frame_h))
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)

        if result.pose_landmarks:
            lms = result.pose_landmarks.landmark
            h_val = landmark_height_normalized(lms[lm_id.value])

            # Angle articulaire
            a_lm, b_lm, c_lm = (lms[LANDMARK_MAP[n].value] for n in triplet)
            a = landmark_to_xy(a_lm, frame_w, frame_h)
            b = landmark_to_xy(b_lm, frame_w, frame_h)
            c = landmark_to_xy(c_lm, frame_w, frame_h)
            ang = angle_between(a, b, c)
        else:
            # Landmark non détecté → on interpole plus tard
            h_val = np.nan
            ang   = np.nan

        heights.append(h_val)
        angles.append(ang)
        frames_bgr.append((frame, result.pose_landmarks))

    cap.release()
    pose.close()

    # Interpolation linéaire des NaN
    heights = _interpolate_nan(np.array(heights, dtype=np.float32))
    angles  = _interpolate_nan(np.array(angles,  dtype=np.float32))

    print(f"  ✓ {len(heights)} frames analysées | FPS {fps:.1f}")
    return heights, angles, frames_bgr, fps, total_frames


def _interpolate_nan(arr: np.ndarray) -> np.ndarray:
    """Interpolation linéaire des NaN dans un tableau 1D."""
    nans = np.isnan(arr)
    if not nans.any():
        return arr
    idx = np.arange(len(arr))
    arr[nans] = np.interp(idx[nans], idx[~nans], arr[~nans])
    return arr


# ════════════════════════════════════════════════════════════════════════
# Motif de référence
# ════════════════════════════════════════════════════════════════════════

def build_reference_pattern(signal: np.ndarray,
                             fps: float,
                             ref_frames: tuple[int, int] | None,
                             smooth_window: int = 11) -> tuple[np.ndarray, int, int]:
    """
    Construit le motif de référence.

    Si ref_frames est fourni, on découpe directement [start, end].
    Sinon, on détecte automatiquement la première répétition via find_peaks
    sur le signal lissé.

    Retourne (pattern, ref_start, ref_end).
    """
    from scipy.signal import find_peaks

    smoothed = savgol_filter(signal, window_length=smooth_window, polyorder=2)

    if ref_frames is not None:
        s, e = ref_frames
        print(f"  Motif de référence : frames [{s} → {e}]")
        return smoothed[s:e], s, e

    # Auto-détection : pic + creux les plus proches pour délimiter un cycle
    threshold = float(np.mean(smoothed) + 0.3 * np.std(smoothed))
    peaks, _  = find_peaks(smoothed, height=threshold, distance=int(fps * 0.5))

    if len(peaks) < 2:
        # Fallback : on prend 1 seconde centrée sur le premier pic ou milieu
        mid   = peaks[0] if len(peaks) == 1 else len(signal) // 2
        half  = int(fps)
        s, e  = max(0, mid - half), min(len(signal), mid + half)
        print(f"  Motif auto (fallback) : frames [{s} → {e}]")
        return smoothed[s:e], s, e

    # ── Cycle complet : creux AVANT le premier pic → creux APRÈS le premier pic ──
    # Un curl = bas → haut → bas. Prendre pic→pic capture seulement la moitié.
    from scipy.signal import find_peaks as _fp
    troughs, _ = _fp(-smoothed, distance=int(fps * 0.3))

    # Creux juste avant peaks[0]
    troughs_before = troughs[troughs < peaks[0]]
    s = int(troughs_before[-1]) if len(troughs_before) else max(0, peaks[0] - int(fps * 0.5))

    # Creux juste après peaks[0] (mais avant peaks[1] si possible)
    troughs_after = troughs[(troughs > peaks[0]) & (troughs < (peaks[1] + int(fps * 0.3)))]
    e = int(troughs_after[0]) if len(troughs_after) else min(len(signal), peaks[0] + int(fps * 0.5))

    print(f"  Motif auto détecté : frames [{s} → {e}] (durée {(e-s)/fps:.2f}s, cycle complet creux→pic→creux)")
    return smoothed[s:e], s, e


# ════════════════════════════════════════════════════════════════════════
# Rendu vidéo annoté
# ════════════════════════════════════════════════════════════════════════

def render_annotated_video(frames_bgr: list,
                           heights_smooth: np.ndarray,
                           angles_smooth: np.ndarray,
                           repetitions: list[dict],
                           pattern_start: int,
                           landmark_name: str,
                           joint_name: str,
                           fps: float,
                           output_path: str,
                           frame_w: int = 640,
                           frame_h: int = 360) -> None:
    """Génère la vidéo annotée avec squelette, signal miniature et compteur."""

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))

    rep_starts = {r["start"] for r in repetitions}
    rep_ends   = set()
    for r in repetitions:
        rep_ends.update(range(r["start"], r["end"] + 1))

    total_reps  = len(repetitions)
    reps_so_far = 0

    # Mini graphe du signal (fond sombre)
    MINI_W, MINI_H = 280, 80

    for i, (frame, pose_lms) in enumerate(frames_bgr):
        annotated = frame.copy()

        # ── Squelette MediaPipe ─────────────────────────────────────────
        if pose_lms:
            mp_drawing.draw_landmarks(
                annotated,
                pose_lms,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(
                    color=(0, 255, 120), thickness=2, circle_radius=3),
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=(200, 200, 200), thickness=1),
            )

        # ── Compteur de reps ────────────────────────────────────────────
        if i in rep_starts:
            reps_so_far += 1
        in_rep = i in rep_ends

        color_rep = (0, 255, 0) if in_rep else (255, 255, 255)
        cv2.putText(annotated,
                    f"Reps : {reps_so_far}/{total_reps}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, color_rep, 2)

        if i == pattern_start:
            cv2.putText(annotated, "[ REFERENCE ]",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 200, 255), 2)

        # ── Valeurs courantes ───────────────────────────────────────────
        h_val = float(heights_smooth[i]) if i < len(heights_smooth) else 0.0
        a_val = float(angles_smooth[i])  if i < len(angles_smooth)  else 0.0
        cv2.putText(annotated,
                    f"{landmark_name.replace('_', ' ').lower()}: {h_val:.3f}",
                    (10, frame_h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1)
        cv2.putText(annotated,
                    f"{joint_name}: {a_val:.1f}deg",
                    (10, frame_h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1)

        # ── Mini graphe signal ──────────────────────────────────────────
        mini_bg  = np.zeros((MINI_H, MINI_W, 3), dtype=np.uint8)
        n_pts    = min(i + 1, MINI_W)
        start_pt = max(0, i + 1 - MINI_W)
        seg      = heights_smooth[start_pt: i + 1]

        if len(seg) >= 2:
            seg_norm = (seg - seg.min()) / (seg.max() - seg.min() + 1e-8)
            ys = ((1 - seg_norm) * (MINI_H - 8) + 4).astype(int)
            xs = np.linspace(0, MINI_W - 1, len(ys)).astype(int)
            for k in range(len(xs) - 1):
                cv2.line(mini_bg, (xs[k], ys[k]), (xs[k+1], ys[k+1]),
                         (0, 200, 255), 1)
            # Point courant
            cv2.circle(mini_bg, (xs[-1], ys[-1]), 3, (0, 255, 180), -1)

        cv2.putText(mini_bg, "height signal",
                    (4, MINI_H - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (150, 150, 150), 1)

        # Incrustation coin bas-droit
        y1_m = frame_h - MINI_H
        annotated[y1_m:frame_h, frame_w - MINI_W:frame_w] = mini_bg

        out.write(annotated)

    out.release()
    print(f"  ✓ Vidéo annotée : {output_path}")


# ════════════════════════════════════════════════════════════════════════
# Visualisation récapitulative
# ════════════════════════════════════════════════════════════════════════

def plot_summary(heights: np.ndarray,
                 heights_smooth: np.ndarray,
                 angles_smooth: np.ndarray,
                 dtw_centers: np.ndarray,
                 dtw_scores: np.ndarray,
                 repetitions: list[dict],
                 pattern_start: int,
                 pattern_end: int,
                 fps: float,
                 landmark_name: str,
                 joint_name: str,
                 output_path: str) -> None:

    times = np.arange(len(heights)) / fps
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=False)
    fig.suptitle("Analyse squelette + DTW", fontsize=14, fontweight="bold")

    # ── Axe 1 : signal de hauteur ─────────────────────────────────────
    ax = axes[0]
    t_full = times
    ax.plot(t_full, heights, alpha=0.3, color="gray", linewidth=0.8, label="Brut")
    ax.plot(t_full, heights_smooth, color="steelblue", linewidth=1.5, label="Lissé")

    # Motif de référence
    ax.axvspan(pattern_start / fps, pattern_end / fps,
               alpha=0.2, color="gold", label="Motif référence")

    # Répétitions détectées
    for k, r in enumerate(repetitions):
        ax.axvspan(r["start"] / fps, r["end"] / fps,
                   alpha=0.15, color="lime")
        ax.axvline(r["center"] / fps, color="lime",
                   linewidth=1.0, linestyle="--",
                   label="Répétition" if k == 0 else "")

    ax.set_ylabel(f"Hauteur normalisée\n({landmark_name})")
    ax.set_xlabel("Temps (s)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"Signal de hauteur — {len(repetitions)} répétitions détectées")

    # ── Axe 2 : angle articulaire ──────────────────────────────────────
    ax = axes[1]
    t_angle = np.arange(len(angles_smooth)) / fps
    ax.plot(t_angle, angles_smooth, color="tomato", linewidth=1.5)
    for r in repetitions:
        ax.axvspan(r["start"] / fps, r["end"] / fps,
                   alpha=0.12, color="lime")
    ax.set_ylabel(f"Angle (°)\n({joint_name})")
    ax.set_xlabel("Temps (s)")
    ax.set_title("Angle articulaire au cours du temps")
    ax.set_xlim(0, t_full[-1])

    # ── Axe 3 : score DTW glissant ─────────────────────────────────────
    ax = axes[2]
    t_dtw = dtw_centers / fps
    ax.plot(t_dtw, dtw_scores, color="mediumpurple", linewidth=1.2, label="Score DTW")
    threshold = float(np.percentile(dtw_scores, 25))
    ax.axhline(threshold, color="orange", linestyle="--",
               linewidth=1.0, label=f"Seuil (P25 = {threshold:.3f})")
    for r in repetitions:
        ax.axvline(r["center"] / fps, color="lime",
                   linewidth=1.0, linestyle=":")
    ax.set_ylabel("Distance DTW normalisée\n(plus bas = meilleure correspondance)")
    ax.set_xlabel("Temps (s)")
    ax.set_title("DTW fenêtre glissante — score de similarité avec le motif")
    ax.legend(fontsize=8)
    ax.set_xlim(0, t_dtw[-1] if len(t_dtw) > 0 else 1)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Graphique : {output_path}")


# ════════════════════════════════════════════════════════════════════════
# Export CSV
# ════════════════════════════════════════════════════════════════════════

def export_signal_csv(heights: np.ndarray,
                      angles: np.ndarray,
                      fps: float,
                      path: str) -> None:
    df = pd.DataFrame({
        "frame"    : np.arange(len(heights)),
        "time_s"   : np.arange(len(heights)) / fps,
        "height"   : heights,
        "angle_deg": angles,
    })
    df.to_csv(path, index=False)
    print(f"  ✓ Signal CSV : {path}")


def export_reps_csv(repetitions: list[dict], fps: float, path: str) -> None:
    rows = []
    for k, r in enumerate(repetitions):
        rows.append({
            "rep"       : k + 1,
            "start_frame": r["start"],
            "end_frame"  : r["end"],
            "center_frame":r["center"],
            "start_s"   : r["start"] / fps,
            "end_s"     : r["end"]   / fps,
            "duration_s": (r["end"] - r["start"]) / fps,
            "dtw_score" : r["dtw_score"],
        })
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  ✓ Répétitions CSV : {path}")


# ════════════════════════════════════════════════════════════════════════
# Point d'entrée
# ════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Analyse squelette MediaPipe + DTW",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    p.add_argument("video", help="Chemin vers la vidéo source")
    p.add_argument("--landmark",
                   default="RIGHT_WRIST",
                   choices=list(LANDMARK_MAP.keys()),
                   help="Landmark MediaPipe pour le signal de hauteur")
    p.add_argument("--joint",
                   default="coude_droit",
                   choices=list(JOINT_TRIPLETS.keys()),
                   help="Articulation pour le calcul d'angle")
    p.add_argument("--ref-frames",
                   nargs=2, type=int, metavar=("START", "END"),
                   default=None,
                   help="Frames de début et fin du motif de référence")
    p.add_argument("--dtw-radius",
                   type=float, default=0.3,
                   help="Rayon bande Sakoe-Chiba (0=strict, 1=libre, défaut 0.3)")
    p.add_argument("--output-dir",
                   default="outputs_skeleton",
                   help="Dossier de sortie")
    p.add_argument("--no-video",
                   action="store_true",
                   help="Ne génère pas la vidéo annotée")
    p.add_argument("--signal",
                   default="auto",
                   choices=["height", "angle", "auto"],
                   help="Signal DTW : height=hauteur landmark, angle=angle articulaire, auto=meilleur des deux")
    p.add_argument("--dtw-threshold",
                   type=float, default=0.5,
                   help="Score DTW max pour valider un cycle comme répétition (défaut: 0.5)")
    p.add_argument("--min-rep-duration",
                   type=float, default=0.3,
                   help="Durée minimale d'une répétition en secondes (défaut: 0.3)")
    p.add_argument("--frame-w", type=int, default=640)
    p.add_argument("--frame-h", type=int, default=360)
    return p.parse_args()

def save_dtw_full_plot(signal, pattern, centers, scores, fps, repetitions, out_path):
    import numpy as np
    import matplotlib.pyplot as plt

    t_signal = np.arange(len(signal)) / fps
    t_pattern = np.arange(len(pattern)) / fps
    t_dtw = centers / fps

    plt.figure(figsize=(14, 6))

    # =========================
    # 1. SIGNAL GLOBAL
    # =========================
    plt.plot(t_signal, signal, label="Signal vidéo", alpha=0.6)

    # =========================
    # 2. PATTERN DE RÉFÉRENCE
    # =========================
    plt.plot(t_pattern, pattern, label="Pattern (référence)", linewidth=2)

    # =========================
    # 3. SCORE DTW
    # =========================
    plt.plot(t_dtw, scores, color="red", label="DTW score", linewidth=1)

    # =========================
    # 4. RÉPÉTITIONS DETECTÉES
    # =========================
    for i, r in enumerate(repetitions):
        plt.axvspan(r["start"]/fps, r["end"]/fps, alpha=0.2, color="green")
        plt.axvline(r["center"]/fps, color="green", linestyle="--")

    # =========================
    # STYLE
    # =========================
    plt.title("Analyse DTW complète (signal vs pattern + matching)")
    plt.xlabel("Temps (s)")
    plt.ylabel("Amplitude / distance")

    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    print(f"✓ DTW FULL graph saved: {out_path}")
def save_mediapipe_frame(frame, landmarks, out_path):
    img = frame.copy()

    if landmarks:
        mp_drawing.draw_landmarks(
            img,
            landmarks,
            mp_pose.POSE_CONNECTIONS
        )

    cv2.imwrite(out_path, img)
    print(f"✓ MediaPipe frame saved: {out_path}")
def main():
    args = parse_args()

    video_path = args.video
    assert Path(video_path).exists(), f"Vidéo introuvable : {video_path}"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    video_stem = Path(video_path).stem

    print(f"\n{'═'*60}")
    print(f"  Vidéo        : {video_path}")
    print(f"  Landmark     : {args.landmark}")
    print(f"  Articulation : {args.joint}")
    print(f"  Sortie       : {out_dir}/")
    print(f"{'═'*60}\n")

    # ── 1. Extraction BlazePose ─────────────────────────────────────────
    print("[ 1/4 ] Extraction du squelette (BlazePose)…")
    heights, angles, frames_bgr, fps, total_frames = extract_skeleton(
        video_path,
        landmark_name=args.landmark,
        joint_name=args.joint,
        frame_w=args.frame_w,
        frame_h=args.frame_h,
    )

    # Lissage Savitzky-Golay
    win = min(11, len(heights) // 4 * 2 + 1)   # doit être impair
    win = win if win >= 3 else 3
    heights_smooth = savgol_filter(heights, window_length=win, polyorder=2)
    angles_smooth  = savgol_filter(angles,  window_length=win, polyorder=2)

    # ── Choix du signal DTW ─────────────────────────────────────────────
    # Pour un curl/press l'angle varie beaucoup plus que la hauteur du poignet
    # (surtout si la personne est penchée). On normalise les deux signaux et on
    # choisit celui qui a la plus grande variance relative.
    def _norm01(s):
        mn, mx = s.min(), s.max()
        return (s - mn) / (mx - mn + 1e-8)

    h_norm = _norm01(heights_smooth)
    a_norm = _norm01(angles_smooth)

    if args.signal == "auto":
        var_h = float(np.var(h_norm))
        var_a = float(np.var(a_norm))
        chosen = "angle" if var_a > var_h else "height"
        print(f"  Signal auto : var(height)={var_h:.4f}  var(angle)={var_a:.4f}  → {chosen}")
    else:
        chosen = args.signal

    if chosen == "angle":
        # Inverser l'angle : curl = angle qui DIMINUE (bras plié)
        # → on veut des pics (valeur haute = rep complète) donc on inverse
        dtw_signal = 1.0 - a_norm
        print(f"  Signal DTW  : angle coude (inversé) — pic = bras plié")
    else:
        dtw_signal = h_norm
        print(f"  Signal DTW  : hauteur landmark")

    # ── 2. Plage temporelle ─────────────────────────────────────────────
    print("\n[ 2/4 ] Plage temporelle…")
    if args.ref_frames:
        roi_start, roi_end = tuple(args.ref_frames)
        print(f"  Plage (argument) : [{roi_start} → {roi_end}]")
    else:
        roi_start, roi_end = 0, len(dtw_signal) - 1
        print(f"  Plage : vidéo entière [{roi_start} → {roi_end}]")

    # ── Motif de référence (premier cycle dans la ROI) ──────────────────
    print("\n  Construction du motif de référence…")
    pattern, pat_start, pat_end = build_reference_pattern(
        dtw_signal[roi_start:roi_end], fps, ref_frames=None
    )
    # Remettre les indices en absolu
    pat_start += roi_start
    pat_end   += roi_start
    print(f"  Motif : [{pat_start} → {pat_end}]  ({(pat_end-pat_start)/fps:.2f}s)")

    if len(pattern) < 4:
        sys.exit("❌  Motif trop court. Sélectionne une plage plus longue ou utilise --ref-frames.")

    # ── 3. DTW cycle-à-cycle ────────────────────────────────────────────
    print(f"\n[ 3/4 ] DTW cycle-à-cycle (radius={args.dtw_radius})…")
    repetitions, dtw_centers, dtw_scores = dtw_cycle_by_cycle(
        dtw_signal, pattern, fps,
        roi_start, roi_end,
        radius=args.dtw_radius,
        min_rep_duration=args.min_rep_duration,
        dtw_threshold=args.dtw_threshold,
    )

    # Métriques résumées
    cadence      = len(repetitions) / (total_frames / fps / 60.0)
    durations    = [(r["end"] - r["start"]) / fps for r in repetitions]
    avg_duration = float(np.mean(durations)) if durations else 0.0

    print(f"\n  ┌─ Résultats ─────────────────────────────────────")
    print(f"  │  Répétitions détectées : {len(repetitions)}")
    print(f"  │  Cadence               : {cadence:.1f} reps/min")
    print(f"  │  Durée moy. par rep    : {avg_duration:.2f}s")
    if repetitions:
        scores_rep = [r["dtw_score"] for r in repetitions]
        print(f"  │  Score DTW moyen       : {np.mean(scores_rep):.4f}")
    print(f"  └────────────────────────────────────────────────")

    # ── 4. Exports ──────────────────────────────────────────────────────
    print(f"\n[ 4/4 ] Exports…")

    export_signal_csv(
        heights_smooth, angles_smooth, fps,
        str(out_dir / f"{video_stem}_signal.csv")
    )
    export_reps_csv(
        repetitions, fps,
        str(out_dir / f"{video_stem}_repetitions.csv")
    )
    plot_summary(
        dtw_signal, dtw_signal, angles_smooth,
        np.arange(len(dtw_scores)), dtw_scores,
        repetitions, pat_start, pat_end,
        fps, args.landmark, args.joint,
        str(out_dir / f"{video_stem}_plot.png")
    )

    if not args.no_video:
        render_annotated_video(
            frames_bgr,
            dtw_signal,
            angles_smooth,
            repetitions,
            pat_start,
            args.landmark,
            args.joint,
            fps,
            str(out_dir / f"{video_stem}_annotated.mp4"),
            frame_w=args.frame_w,
            frame_h=args.frame_h,
        )
        # ================================
    # 🧍‍♂️ MEDIA PIPE IMAGE (frame fixe)
    # ================================
    mid_idx = len(frames_bgr) // 2
    frame, landmarks = frames_bgr[mid_idx]

    mp_img_path = str(out_dir / f"{video_stem}_mediapipe_frame.png")
    save_mediapipe_frame(frame, landmarks, mp_img_path)

    # ================================
    # 📊 DTW SNAPSHOT IMAGE
    # ================================
    dtw_img_path = str(out_dir / f"{video_stem}_dtw_snapshot.png")

    save_dtw_full_plot(
        dtw_signal,
        pattern,
        np.arange(len(dtw_scores)),   # centres denses = toutes les frames
        dtw_scores,
        fps,
        repetitions,
        str(out_dir / f"{video_stem}_dtw_full.png")
    )

    print(f"\n✓ Terminé — résultats dans {out_dir}/")



if __name__ == "__main__":
    main()