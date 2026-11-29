#!/usr/bin/env python3
"""
soutenance_classique.py — Une vidéo side-by-side par méthode classique

Génère une vidéo par méthode :
  01_farneback.mp4          Original  | Farneback HSV
  02_lucas_kanade.mp4       Original  | Lucas-Kanade sparse (points tracés)
  03_csrt.mp4               Original  | CSRT tracker (bbox)
  04_kcf.mp4                Original  | KCF tracker  (bbox)
  05_heatmap.mp4            Original  | Heatmap accumulée (overlay)
  06_bgs_mog2.mp4           Original  | Background subtraction MOG2
  07_multi_roi.mp4          ROI 1     | ROI 2  (signal + asymétrie)
  08_stride.mp4             stride=1  | stride=AUTO (flux moins calculé)

Chaque vidéo :
  - Fond noir, séparateur fin au centre
  - Titre de la méthode en bas à gauche (petit, discret)
  - Pas de texte superflu

Usage :
  python soutenance_classique.py <video> [options]

Options :
  --output-dir  DIR   (défaut: outputs_soutenance/)
  --width       INT   (défaut: 1280)
  --height      INT   (défaut: 360)
  --fps         INT   (défaut: 30)
  --max-frames  INT   (défaut: 0 = tout)
  --roi X Y W H       ROI manuelle (sinon centre auto)
  --target-diff FLOAT Seuil stride adaptatif (défaut: 3.0)
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─── Constantes visuelles ─────────────────────────────────────────────────────
BG       = (12, 12, 16)
SEP_COL  = (40, 40, 52)
LABEL_COL= (90, 90, 100)
SEP_W    = 2
FONT     = cv2.FONT_HERSHEY_DUPLEX

LK_PARAMS    = dict(winSize=(15,15), maxLevel=2,
                    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 20, 0.03))
SHI_PARAMS   = dict(maxCorners=80, qualityLevel=0.01, minDistance=7, blockSize=7)


# ─── Utilitaires ─────────────────────────────────────────────────────────────

def auto_roi(W, H, ratio=0.30):
    rw = int(W * ratio); rh = int(H * ratio)
    return (W//2 - rw//2, H//2 - rh//2, rw, rh)

def flow_hsv(flow):
    mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
    h = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
    h[...,0] = ang * 180/np.pi/2
    h[...,1] = 255
    h[...,2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(h, cv2.COLOR_HSV2BGR)

def label(img, text, x=8, y=None):
    if y is None: y = img.shape[0] - 10
    cv2.putText(img, text, (x, y), FONT, 0.5, LABEL_COL, 1, cv2.LINE_AA)

def writer(path, fps, W, H):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w = cv2.VideoWriter(str(path), fourcc, fps, (W, H))
    assert w.isOpened(), f"Impossible de créer {path}"
    return w

def sbs(left, right, W, H, label_l="", label_r=""):
    """Compose une frame side-by-side W×H avec séparateur."""
    half = (W - SEP_W) // 2
    canvas = np.full((H, W, 3), BG, dtype=np.uint8)
    if left  is not None: canvas[:, :half]            = cv2.resize(left,  (half, H))
    if right is not None: canvas[:, half+SEP_W:]      = cv2.resize(right, (half, H))
    canvas[:, half:half+SEP_W] = SEP_COL
    if label_l: label(canvas, label_l, x=8)
    if label_r: label(canvas, label_r, x=half+SEP_W+8)
    return canvas

def open_video(path):
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened()
    fps   = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, fps, total

def progress(i, N, name):
    if (i+1) % 60 == 0 or i == N-1:
        pct = int(100*(i+1)/N)
        print(f"  {name:<25} [{('█'*(pct//5)).ljust(20,'░')}] {pct}%", end="\r")
    if i == N-1:
        print()


# ─── 01 — Farneback HSV ──────────────────────────────────────────────────────

def render_farneback(video, roi, fps, N, out_path, W, H, max_f):
    cap, _, _ = open_video(video)
    ret, frame = cap.read(); frame = cv2.resize(frame, (W, H))
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    w = writer(out_path, fps, W*2, H)
    rx, ry, rw, rh = roi
    n = 0
    while n < N:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame, (W, H))
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow  = cv2.calcOpticalFlowFarneback(prev_gray, gray, None,
                    0.5, 3, 15, 3, 5, 1.2, 0)
        right = flow_hsv(flow)
        # vecteurs dans la ROI
        left = frame.copy()
        for fy in range(ry, min(ry+rh, H), 14):
            for fx in range(rx, min(rx+rw, W), 14):
                dx, dy = flow[fy, fx]
                cv2.arrowedLine(left,(fx,fy),(int(fx+dx*2),int(fy+dy*2)),(0,230,120),1,tipLength=0.4)
        cv2.rectangle(left,  (rx,ry),(rx+rw,ry+rh),(80,80,90),1)
        cv2.rectangle(right, (rx,ry),(rx+rw,ry+rh),(80,80,90),1)
        w.write(sbs(left, right, W*2, H, "Original", "Farneback"))
        prev_gray = gray; n += 1
        progress(n-1, N, "Farneback")
    cap.release(); w.release()


# ─── 02 — Lucas-Kanade sparse ────────────────────────────────────────────────

def render_lk(video, roi, fps, N, out_path, W, H):
    cap, _, _ = open_video(video)
    ret, frame = cap.read(); frame = cv2.resize(frame, (W, H))
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rx, ry, rw, rh = roi
    mask = np.zeros_like(prev_gray); mask[ry:ry+rh, rx:rx+rw] = 255
    prev_pts = cv2.goodFeaturesToTrack(prev_gray, mask=mask, **SHI_PARAMS)
    w = writer(out_path, fps, W*2, H)
    trail = np.zeros((H, W, 3), dtype=np.uint8)   # trainée persistante
    n = 0; REDET = 15
    while n < N:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame, (W, H))
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        right = frame.copy()
        if prev_pts is not None and len(prev_pts):
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None, **LK_PARAMS)
            good_old = prev_pts[status==1]; good_new = next_pts[status==1]
            for p_old, p_new in zip(good_old, good_new):
                a = tuple(p_old.ravel().astype(int))
                b = tuple(p_new.ravel().astype(int))
                cv2.line(trail, a, b, (0, 200, 100), 1)
                cv2.circle(right, b, 3, (0, 230, 120), -1)
            prev_pts = good_new.reshape(-1,1,2) if len(good_new) else None
        # fondu de la trainée
        trail = (trail * 0.93).astype(np.uint8)
        right = cv2.add(right, trail)
        cv2.rectangle(right, (rx,ry),(rx+rw,ry+rh),(80,80,90),1)
        cv2.rectangle(frame, (rx,ry),(rx+rw,ry+rh),(80,80,90),1)
        if n % REDET == 0:
            prev_pts = cv2.goodFeaturesToTrack(gray, mask=mask, **SHI_PARAMS)
        w.write(sbs(frame, right, W*2, H, "Original", "Lucas-Kanade"))
        prev_gray = gray; n += 1
        progress(n-1, N, "Lucas-Kanade")
    cap.release(); w.release()


# ─── 03+04 — Tracker (CSRT ou KCF) ──────────────────────────────────────────

def render_tracker(video, roi, fps, N, out_path, W, H, tracker_type):
    _lut = {"CSRT": cv2.TrackerCSRT_create, "KCF": cv2.TrackerKCF_create}
    cap, _, _ = open_video(video)
    ret, frame = cap.read(); frame = cv2.resize(frame, (W, H))
    tracker = _lut[tracker_type](); tracker.init(frame, roi)
    cur = roi
    history = []
    w = writer(out_path, fps, W*2, H)
    n = 0
    while n < N:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame, (W, H))
        ok, bbox = tracker.update(frame)
        if ok: cur = tuple(int(v) for v in bbox)
        rx, ry, rw, rh = cur
        cx, cy = rx+rw//2, ry+rh//2
        history.append((cx, cy))
        right = frame.copy()
        col = (0,220,100) if ok else (60,60,220)
        cv2.rectangle(right, (rx,ry),(rx+rw,ry+rh), col, 2)
        # trainée de la bbox
        for k in range(1, min(40, len(history))):
            alpha = k / 40
            c = (0, int(180*alpha), int(80*alpha))
            cv2.line(right, history[-k-1], history[-k], c, 1)
        left = frame.copy()
        cv2.rectangle(left, (rx,ry),(rx+rw,ry+rh),(70,70,80),1)
        w.write(sbs(left, right, W*2, H, "Original", tracker_type))
        n += 1; progress(n-1, N, tracker_type)
    cap.release(); w.release()


# ─── 05 — Heatmap accumulée ──────────────────────────────────────────────────

def render_heatmap(video, roi, fps, N, out_path, W, H):
    # Passe 1 : accumulation
    cap, _, _ = open_video(video)
    ret, frame = cap.read(); frame = cv2.resize(frame, (W, H))
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    heatmap = np.zeros((H, W), dtype=np.float32)
    n = 0
    while n < N:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame, (W, H))
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow  = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5,3,15,3,5,1.2,0)
        mag, _ = cv2.cartToPolar(flow[...,0], flow[...,1])
        heatmap += mag
        prev_gray = gray; n += 1
    cap.release()
    heatmap /= max(n, 1)

    # Passe 2 : rendu avec heatmap progressive
    cap, _, _ = open_video(video)
    ret, frame = cap.read(); frame = cv2.resize(frame, (W, H))
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    live_heat = np.zeros((H, W), dtype=np.float32)
    w = writer(out_path, fps, W*2, H)
    n = 0; rx, ry, rw, rh = roi
    while n < N:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame, (W, H))
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow  = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5,3,15,3,5,1.2,0)
        mag, _ = cv2.cartToPolar(flow[...,0], flow[...,1])
        live_heat += mag * 0.3   # accumulation progressive (plus lisible)
        h_norm = cv2.normalize(live_heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        h_col  = cv2.applyColorMap(h_norm, cv2.COLORMAP_JET)
        right  = cv2.addWeighted(frame, 0.45, h_col, 0.55, 0)
        cv2.rectangle(right, (rx,ry),(rx+rw,ry+rh),(80,80,90),1)
        left = frame.copy()
        cv2.rectangle(left,  (rx,ry),(rx+rw,ry+rh),(80,80,90),1)
        w.write(sbs(left, right, W*2, H, "Original", "Heatmap accumulée"))
        prev_gray = gray; n += 1
        progress(n-1, N, "Heatmap")
    cap.release(); w.release()


# ─── 06 — Background subtraction MOG2 ───────────────────────────────────────

def render_bgs(video, fps, N, out_path, W, H):
    bg_sub = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=50,
                                                  detectShadows=False)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    cap, _, _ = open_video(video)
    w = writer(out_path, fps, W*2, H)
    traj = []
    n = 0
    while n < N:
        ret, frame = cap.read()
        if not ret: break
        frame  = cv2.resize(frame, (W, H))
        fg     = bg_sub.apply(frame)
        fg     = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        M = cv2.moments(fg)
        if M["m00"] > 0:
            traj.append((int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])))
        elif traj: traj.append(traj[-1])
        right = cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR)
        # dessin trajectoire sur la droite
        for k in range(1, min(50, len(traj))):
            alpha = k/50
            cv2.line(right, traj[-k-1], traj[-k],
                     (0, int(200*alpha), int(100*alpha)), 2)
        if traj: cv2.circle(right, traj[-1], 5, (0,230,120), -1)
        w.write(sbs(frame, right, W*2, H, "Original", "BGS MOG2"))
        n += 1; progress(n-1, N, "BGS MOG2")
    cap.release(); w.release()


# ─── 07 — Multi-ROI + signal comparé ────────────────────────────────────────

def render_multi_roi(video, fps, N, out_path, W, H):
    """2 ROIs gauche/droite — signal de mouvement comparé en incrustation."""
    rw = int(W*0.22); rh = int(H*0.35)
    roi1 = (int(W*0.15), int(H*0.30), rw, rh)
    roi2 = (int(W*0.63), int(H*0.30), rw, rh)
    COLORS = [(0,220,120), (0,160,240)]

    cap, _, _ = open_video(video)
    ret, frame = cap.read(); frame = cv2.resize(frame, (W, H))
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    w = writer(out_path, fps, W*2, H)

    signals = [[], []]
    n = 0
    while n < N:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame, (W, H))
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow  = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5,3,15,3,5,1.2,0)

        left  = frame.copy()
        right = frame.copy()

        for idx, (rx,ry,rw_,rh_), col in zip([0,1],[roi1,roi2],COLORS):
            roi_flow = flow[ry:ry+rh_, rx:rx+rw_]
            mag, _ = cv2.cartToPolar(roi_flow[...,0], roi_flow[...,1])
            signals[idx].append(float(np.mean(mag)))
            cv2.rectangle(left,  (rx,ry),(rx+rw_,ry+rh_), col, 2)
            cv2.rectangle(right, (rx,ry),(rx+rw_,ry+rh_), col, 2)

        # Mini graphe comparatif sur le côté droit
        graph = _mini_graph(signals[0], signals[1], COLORS, w=300, h=120)
        gh, gw = graph.shape[:2]
        right[H-gh-6:H-6, W-gw-6:W-6] = graph

        w.write(sbs(left, right, W*2, H, "ROIs visualisées", "Signal comparé"))
        prev_gray = gray; n += 1
        progress(n-1, N, "Multi-ROI")
    cap.release(); w.release()


def _mini_graph(s1, s2, colors, w=300, h=120):
    fig, ax = plt.subplots(figsize=(w/80, h/80), dpi=80)
    fig.patch.set_facecolor("#0d0d14")
    ax.set_facecolor("#0d0d14")
    c1 = tuple(v/255 for v in colors[0][::-1])
    c2 = tuple(v/255 for v in colors[1][::-1])
    if s1: ax.plot(s1, color=c1, linewidth=1.0, label="ROI 1")
    if s2: ax.plot(s2, color=c2, linewidth=1.0, label="ROI 2")
    ax.legend(fontsize=5, loc="upper left", facecolor="#0d0d14",
              labelcolor="white", edgecolor="none")
    ax.tick_params(colors="#505060")
    for spine in ax.spines.values(): spine.set_color("#2a2a3a")
    fig.tight_layout(pad=0.2)
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(fig.canvas.get_width_height()[::-1]+(4,))[...,:3]
    plt.close(fig)
    return cv2.cvtColor(cv2.resize(buf, (w, h)), cv2.COLOR_RGB2BGR)


# ─── 08 — Stride adaptatif ───────────────────────────────────────────────────

def render_stride(video, fps, N, out_path, W, H, target_diff):
    """Gauche = flux calculé à chaque frame | Droite = flux avec stride auto."""
    # Calcul du stride
    cap, _, _ = open_video(video)
    frames_g = []
    n = 0
    while n < min(N, 120):
        ret, f = cap.read()
        if not ret: break
        f = cv2.resize(f, (W, H))
        frames_g.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        n += 1
    cap.release()
    diffs = [float(np.mean(np.abs(frames_g[i+1].astype(np.float32)
                                  - frames_g[i].astype(np.float32))))
             for i in range(len(frames_g)-1)]
    med = float(np.median(diffs)) if diffs else 1.0
    stride = max(1, min(8, round(target_diff / med))) if med > 1e-6 else 1

    # Rendu
    cap, _, _ = open_video(video)
    ret, frame = cap.read(); frame = cv2.resize(frame, (W, H))
    prev_gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    w = writer(out_path, fps, W*2, H)
    cache_flow = np.zeros((H, W, 2), dtype=np.float32)  # flow stride (mis à jour tous les `stride` frames)
    n = 0
    while n < N:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame, (W, H))
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Gauche : flux dense chaque frame
        flow1 = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5,3,15,3,5,1.2,0)
        left_vis = flow_hsv(flow1)
        # Droite : flux mis à jour seulement tous les `stride` frames
        if n % stride == 0:
            cache_flow = flow1.copy()
        right_vis = flow_hsv(cache_flow)
        # Labels dynamiques
        cv2.putText(left_vis,  "1 frame/calcul",  (6, H-8), FONT, 0.45, LABEL_COL, 1, cv2.LINE_AA)
        cv2.putText(right_vis, f"1 calcul / {stride} frames", (6, H-8), FONT, 0.45, LABEL_COL, 1, cv2.LINE_AA)
        w.write(sbs(left_vis, right_vis, W*2, H))
        prev_gray = gray; n += 1
        progress(n-1, N, "Stride adaptatif")
    cap.release(); w.release()
    print(f"  Stride calculé automatiquement : {stride}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--output-dir",  default="outputs_soutenance")
    p.add_argument("--width",       type=int,   default=1280)
    p.add_argument("--height",      type=int,   default=360)
    p.add_argument("--fps",         type=int,   default=30)
    p.add_argument("--max-frames",  type=int,   default=0)
    p.add_argument("--roi",         type=int,   nargs=4, metavar=("X","Y","W","H"))
    p.add_argument("--target-diff", type=float, default=3.0)
    return p.parse_args()


def main():
    args = parse_args()
    video = Path(args.video)
    out   = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    assert video.exists(), f"Vidéo introuvable : {video}"

    _, fps, total = open_video(video)
    W, H = args.width // 2, args.height
    N = min(total, args.max_frames) if args.max_frames else total

    # ── Sélection de la ROI ───────────────────────────────────────────────
    if args.roi:
        roi = tuple(args.roi)
        print(f"  ROI (argument) : {roi}")
    else:
        # Lecture de la première frame pour afficher le sélecteur
        cap_tmp = cv2.VideoCapture(str(video))
        ret, first = cap_tmp.read()
        cap_tmp.release()
        assert ret, "Impossible de lire la première frame"
        first = cv2.resize(first, (W, H))

        print("\n  ┌─────────────────────────────────────────────────┐")
        print("  │  Sélectionne la ROI dans la fenêtre qui s'ouvre │")
        print("  │  Clique-glisse pour dessiner le rectangle        │")
        print("  │  ESPACE ou ENTRÉE pour valider — C pour annuler  │")
        print("  └─────────────────────────────────────────────────┘\n")

        raw = cv2.selectROI(
            "ROI — ESPACE pour valider",
            first,
            fromCenter=False,
            showCrosshair=True
        )
        cv2.destroyAllWindows()

        x, y, rw, rh = (int(v) for v in raw)
        assert rw > 0 and rh > 0, \
            "ROI vide. Relance et sélectionne une zone, ou utilise --roi X Y W H"
        roi = (x, y, rw, rh)
        print(f"  ROI sélectionnée : x={x} y={y} w={rw} h={rh}")

    print(f"\n  Vidéo   : {video.name}  ({total} frames @ {fps:.0f}fps)")
    print(f"  Panneau : {W}×{H}  →  sortie {W*2}×{H}")
    print(f"  ROI     : {roi}")
    print(f"  Frames  : {N}\n")

    tasks = [
        ("01_farneback.mp4",   lambda p: render_farneback(video, roi, fps, N, p, W, H, N)),
        ("02_lucas_kanade.mp4",lambda p: render_lk(video, roi, fps, N, p, W, H)),
        ("03_csrt.mp4",        lambda p: render_tracker(video, roi, fps, N, p, W, H, "CSRT")),
        ("04_kcf.mp4",         lambda p: render_tracker(video, roi, fps, N, p, W, H, "KCF")),
        ("05_heatmap.mp4",     lambda p: render_heatmap(video, roi, fps, N, p, W, H)),
        ("06_bgs_mog2.mp4",    lambda p: render_bgs(video, fps, N, p, W, H)),
        ("07_multi_roi.mp4",   lambda p: render_multi_roi(video, fps, N, p, W, H)),
        ("08_stride.mp4",      lambda p: render_stride(video, fps, N, p, W, H, args.target_diff)),
    ]

    for filename, fn in tasks:
        path = out / filename
        print(f"\n  → {filename}")
        fn(path)
        size = path.stat().st_size / 1e6
        print(f"     ✓  {size:.1f} MB")

    print(f"\n{'─'*45}")
    print(f"  {len(tasks)} vidéos dans {out}/")
    for f in sorted(out.iterdir()):
        print(f"    {f.name:<30} {f.stat().st_size/1e6:.1f} MB")
    print(f"{'─'*45}\n")


if __name__ == "__main__":
    main()