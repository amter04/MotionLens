"""
Optical Flow avec sélection de ROI interactive et tracking (KCF / CSRT)
=======================================================================

Fonctionnalités :
- Sélection interactive d'une ROI via cv2.selectROI (clic + glisser)
- Tracking de la ROI avec KCF ou CSRT
- Calcul du flux optique Farneback uniquement dans la zone trackée
- Construction d'un signal temporel de mouvement dans la ROI
- Visualisation en temps réel + sauvegarde de la vidéo annotée
- Graphe du signal superposé sur la vidéo

Utilisation :
    python optical_flow_tracker.py --video biceps_curls.mp4 --tracker CSRT

Commandes pendant l'exécution :
    ESC / Q  : quitter
    R        : resélectionner une ROI
"""

import cv2
import numpy as np
import argparse
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks


# ──────────────────────────────────────────────────────────────────────────────
# UTILITAIRES
# ──────────────────────────────────────────────────────────────────────────────

def create_tracker(tracker_type: str):
    """Crée un tracker OpenCV selon le type demandé (KCF ou CSRT)."""
    tracker_type = tracker_type.upper()
    if tracker_type == "KCF":
        return cv2.TrackerKCF_create()
    elif tracker_type == "CSRT":
        return cv2.TrackerCSRT_create()
    else:
        raise ValueError(f"Tracker inconnu : {tracker_type}. Choisir KCF ou CSRT.")


def select_roi_on_frame(frame, window_name="Sélectionner ROI — Espace/Entrée pour valider, C pour annuler"):
    """
    Affiche la frame et permet à l'utilisateur de sélectionner une ROI.
    Retourne (x, y, w, h) ou None si annulé.
    """
    roi = cv2.selectROI(window_name, frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(window_name)
    x, y, w, h = roi
    if w == 0 or h == 0:
        return None
    return (int(x), int(y), int(w), int(h))


def compute_flow_in_roi(flow, roi):
    """
    Extrait le flux optique dans la ROI et retourne la magnitude moyenne.
    roi : (x, y, w, h)
    """
    x, y, w, h = roi
    # Sécurisation des bornes
    x, y = max(0, x), max(0, y)
    roi_flow = flow[y:y+h, x:x+w]
    if roi_flow.size == 0:
        return 0.0
    mag, _ = cv2.cartToPolar(roi_flow[..., 0], roi_flow[..., 1])
    return float(np.mean(mag))


def create_signal_graph(signal, peaks, current_idx, width=300, height=150):
    """
    Génère une image (numpy array BGR) du graphe du signal jusqu'à current_idx.
    """
    fig, ax = plt.subplots(figsize=(3, 1.5), dpi=72)
    visible = signal[:current_idx]
    ax.plot(visible, color='cyan', linewidth=0.8)
    peaks_visible = [p for p in peaks if p < current_idx]
    if peaks_visible:
        ax.scatter(peaks_visible, signal[peaks_visible], color='red', s=10, zorder=5)
    ax.set_facecolor('#1a1a2e')
    fig.patch.set_facecolor('#1a1a2e')
    ax.tick_params(colors='white', labelsize=5)
    ax.set_title("Signal ROI", color='white', fontsize=6, pad=2)
    ax.spines[:].set_color('#444')
    fig.tight_layout(pad=0.3)
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    img_rgb = buf[:, :, :3]
    plt.close(fig)
    # Convertir RGB → BGR pour OpenCV
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    return cv2.resize(img_bgr, (width, height))


def draw_overlay(frame, roi, tracker_ok, motion_value, frame_idx, beats):
    """Dessine les annotations sur la frame."""
    x, y, w, h = roi

    # Rectangle de tracking
    color_rect = (0, 255, 0) if tracker_ok else (0, 0, 255)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color_rect, 2)

    # Statut tracker
    status_txt = "TRACKING" if tracker_ok else "PERDU - Appuyez R"
    cv2.putText(frame, status_txt, (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_rect, 1, cv2.LINE_AA)

    # Valeur du mouvement dans la ROI
    cv2.putText(frame, f"Mouvement: {motion_value:.3f}",
                (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    # Beat
    if frame_idx in beats:
        cv2.putText(frame, "BEAT", (50, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3, cv2.LINE_AA)

    # Instructions
    cv2.putText(frame, "Q/ESC: quitter | R: resélectionner",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

    return frame



# PIPELINE PRINCIPALE : passe 1 — collecte du signal


def collect_signal(video_path: str, roi_init, tracker_type: str):
    """
    Parcourt la vidéo une première fois pour construire le signal temporel
    de mouvement dans la ROI trackée.

    Retourne :
        signal_raw  : np.array des valeurs de magnitude moyenne par frame
        peaks       : indices des pics (beats) dans le signal lissé
        signal_smooth : signal après lissage Savitzky-Golay
        fps         : fps de la vidéo
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Impossible d'ouvrir la vidéo : {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Première frame
    ret, frame = cap.read()
    if not ret:
        raise IOError("Impossible de lire la première frame.")
    frame = cv2.resize(frame, (640, 360))
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Initialiser le tracker sur la ROI sélectionnée
    tracker = create_tracker(tracker_type)
    tracker.init(frame, roi_init)
    current_roi = roi_init

    signal_raw = []
    tracker_ok = True

    print("[Passe 1] Collecte du signal en cours…")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (640, 360))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Mettre à jour le tracker
        tracker_ok, bbox = tracker.update(frame)
        if tracker_ok:
            current_roi = tuple(int(v) for v in bbox)

        # Flux optique
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

        # Mouvement uniquement dans la ROI
        motion = compute_flow_in_roi(flow, current_roi)
        signal_raw.append(motion)

        prev_gray = gray

        n = len(signal_raw)
        if n % 50 == 0:
            pct = int(100 * n / max(frame_count, 1))
            print(f"  Frame {n}/{frame_count} ({pct}%)")

    cap.release()
    print(f"[Passe 1] Terminé. {len(signal_raw)} frames analysées.")

    # Lissage et détection des pics
    signal_arr = np.array(signal_raw, dtype=np.float32)
    win_len = min(11, len(signal_arr) if len(signal_arr) % 2 != 0 else len(signal_arr) - 1)
    win_len = max(win_len, 3)
    signal_smooth = savgol_filter(signal_arr, window_length=win_len, polyorder=2)
    peaks, _ = find_peaks(signal_smooth, distance=10)

    print(f"[Analyse] {len(peaks)} beats détectés.")
    return signal_arr, peaks, signal_smooth, fps



# PIPELINE PRINCIPALE : passe 2 — rendu annoté


def render_video(video_path: str, roi_init, tracker_type: str,
                 signal_smooth, peaks, fps, output_path: str):
    """
    Rejoue la vidéo en affichant les annotations et en sauvegardant le résultat.
    Permet de resélectionner la ROI avec la touche R.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Impossible d'ouvrir la vidéo : {video_path}")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (640, 360))

    # Première frame
    ret, frame = cap.read()
    if not ret:
        return
    frame = cv2.resize(frame, (640, 360))
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    tracker = create_tracker(tracker_type)
    tracker.init(frame, roi_init)
    current_roi = roi_init
    tracker_ok = True

    frame_idx = 0
    peaks_set = set(peaks.tolist())

    print("[Passe 2] Rendu en cours… Appuyez sur ESC/Q pour arrêter, R pour resélectionner.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (640, 360))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Mettre à jour le tracker
        tracker_ok, bbox = tracker.update(frame)
        if tracker_ok:
            current_roi = tuple(int(v) for v in bbox)

        # Flux optique — vecteurs dans la ROI
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        rx, ry, rw, rh = current_roi
        step = 12
        for fy in range(ry, min(ry + rh, gray.shape[0]), step):
            for fx in range(rx, min(rx + rw, gray.shape[1]), step):
                dx, dy = flow[fy, fx]
                cv2.arrowedLine(frame,
                                (fx, fy),
                                (int(fx + dx * 2), int(fy + dy * 2)),
                                (0, 255, 0), 1, tipLength=0.4)

        # Valeur du mouvement
        motion_val = 0.0
        if frame_idx < len(signal_smooth):
            motion_val = float(signal_smooth[frame_idx])

        # Overlay
        draw_overlay(frame, current_roi, tracker_ok, motion_val, frame_idx, peaks_set)

        # Graphe en incrustation
        graph = create_signal_graph(signal_smooth, peaks, min(frame_idx, len(signal_smooth)), 300, 130)
        gh, gw, _ = graph.shape
        frame[frame.shape[0] - gh:, frame.shape[1] - gw:] = graph

        out.write(frame)
        cv2.imshow("Optical Flow — ROI Tracker", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):  # ESC ou Q
            break
        elif key == ord('r'):       # Resélectionner ROI
            new_roi = select_roi_on_frame(frame)
            if new_roi:
                current_roi = new_roi
                tracker = create_tracker(tracker_type)
                tracker.init(frame, current_roi)
                tracker_ok = True

        prev_gray = gray
        frame_idx += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"[Passe 2] Terminé. Vidéo sauvegardée : {output_path}")



# MAIN


def main():
    parser = argparse.ArgumentParser(description="Optical Flow avec ROI interactive et tracking")
    parser.add_argument("--video",   default="biceps curls.mp4", help="Chemin vers la vidéo source")
    parser.add_argument("--tracker", default="CSRT", choices=["KCF", "CSRT"],
                        help="Type de tracker : KCF (plus rapide) ou CSRT (plus précis)")
    parser.add_argument("--output",  default="resultat_tracked.mp4", help="Chemin de la vidéo de sortie")
    args = parser.parse_args()

    # 
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"ERREUR : Impossible d'ouvrir '{args.video}'")
        return

    ret, first_frame = cap.read()
    cap.release()
    if not ret:
        print("ERREUR : Impossible de lire la première frame.")
        return

    first_frame = cv2.resize(first_frame, (640, 360))

    print("=" * 60)
    print("  Sélectionnez la zone à tracker avec la souris.")
    print("  Maintenez et glissez pour dessiner le rectangle.")
    print("  Appuyez sur ESPACE ou ENTRÉE pour valider.")
    print("  Appuyez sur C pour annuler.")
    print("=" * 60)

    roi_init = select_roi_on_frame(first_frame)
    if roi_init is None:
        print("Aucune ROI sélectionnée. Abandon.")
        return

    print(f"ROI sélectionnée : x={roi_init[0]}, y={roi_init[1]}, "
          f"w={roi_init[2]}, h={roi_init[3]}")
    print(f"Tracker : {args.tracker}")

    # ── Passe 1 : collecte du signal ──────────────────────────────────────────
    signal_raw, peaks, signal_smooth, fps = collect_signal(
        args.video, roi_init, args.tracker
    )

    # ── Graphe final matplotlib ───────────────────────────────────────────────
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(signal_smooth, label="Signal lissé", color='steelblue')
    plt.scatter(peaks, signal_smooth[peaks], color='red', label="Beats", zorder=5)
    plt.title("Signal de mouvement — ROI trackée")
    plt.xlabel("Frame")
    plt.ylabel("Magnitude moyenne")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(signal_raw, alpha=0.4, color='gray', label="Signal brut")
    plt.plot(signal_smooth, color='steelblue', label="Lissé")
    plt.scatter(peaks, signal_smooth[peaks], color='red', s=20, zorder=5)
    plt.title("Signal brut vs lissé")
    plt.xlabel("Frame")
    plt.legend()

    plt.tight_layout()
    plt.savefig("signal_roi.png", dpi=120)
    plt.show()
    print("Graphe sauvegardé : signal_roi.png")

    # ── Passe 2 : rendu vidéo annoté ─────────────────────────────────────────
    render_video(args.video, roi_init, args.tracker,
                 signal_smooth, peaks, fps, args.output)


if __name__ == "__main__":
    main()
