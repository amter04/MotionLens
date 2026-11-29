#!/usr/bin/env python3
"""
fusion_multimodale.py — Fusion RAFT + MiDaS + ViT par objet DeepSORT

Génère deux vidéos :

  fusion_annotee.mp4
    Vidéo annotée : pour chaque objet tracké, affiche en temps réel
    les 3 features sous forme de mini-barres colorées dans la bbox :
      ■ RAFT magnitude  (rouge   — intensité du mouvement)
      ■ MiDaS depth     (bleu    — profondeur relative 0→1)
      ■ ViT similarity  (vert    — stabilité apparence vs frame précédente)
    + trajectoire 3D (x, y, z=depth) encodée en couleur temps

  midas_separation.mp4
    Side-by-side : original | MiDaS overlay
    Montre que MiDaS sépare visuellement le sujet du fond.
    Chaque bbox DeepSORT est colorée selon sa profondeur moyenne.

Usage :
  python fusion_multimodale.py <video> [options]

Options :
  --output-dir  DIR   (défaut: outputs_fusion/)
  --raft-dir    DIR   (défaut: RAFT/)
  --weights     PATH  (défaut: RAFT/models/raft-sintel.pth)
  --width       INT   (défaut: 640)
  --height      INT   (défaut: 360)
  --fps-out     INT   (défaut: 30)
  --max-frames  INT   (défaut: 0 = tout)
  --iters       INT   Itérations GRU RAFT (défaut: 20)
  --device      STR   cuda / cpu
  --amp               Mixed precision float16
  --vit-batch   INT   (défaut: 8)
"""

import sys, argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.signal import savgol_filter

# ─── Helpers ─────────────────────────────────────────────────────────────────

BG   = (12, 12, 16)
FONT = cv2.FONT_HERSHEY_DUPLEX

def id_color(tid):
    np.random.seed(abs(hash(str(tid))) % (2**31))
    return tuple(int(x) for x in np.random.randint(80, 220, 3))

def depth_to_bgr(d):
    """0=loin (bleu froid) → 1=près (rouge chaud)"""
    r, g, b, _ = cm.plasma(float(np.clip(d, 0, 1)))
    return (int(b*255), int(g*255), int(r*255))

def put(img, text, x, y, scale=0.45, color=(200,200,200), thickness=1):
    cv2.putText(img, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)

def make_writer(path, fps, w, h):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    wr = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert wr.isOpened(), f"Impossible de créer {path}"
    return wr

def progress(i, N, tag=""):
    if (i+1) % 30 == 0 or i == N-1:
        pct = int(100*(i+1)/N)
        bar = "█"*(pct//5) + "░"*(20-pct//5)
        print(f"  [{bar}] {pct}%  {tag}", end="\r")
    if i == N-1:
        print()


# ─── Chargement des modèles ───────────────────────────────────────────────────

def load_raft(raft_dir, weights, device):
    import argparse as _ap
    sys.path.insert(0, str(Path(raft_dir) / "core"))
    from raft import RAFT
    from utils.utils import InputPadder
    args = _ap.Namespace(small=False, mixed_precision=False, alternate_corr=False)
    model = RAFT(args)
    w = torch.load(weights, map_location=device, weights_only=True)
    w = {k.replace("module.", ""): v for k, v in w.items()}
    model.load_state_dict(w)
    model = model.to(device).eval()
    torch.backends.cudnn.benchmark = (device.type == "cuda")
    print(f"  ✓ RAFT   ({device})")
    return model, InputPadder

def load_midas(device):
    midas = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid",
                            pretrained=True, trust_repo=True).to(device).eval()
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    print(f"  ✓ MiDaS  ({device})")
    return midas, transforms.dpt_transform

def load_vit(device):
    from transformers import ViTModel, ViTImageProcessor
    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
    model     = ViTModel.from_pretrained("google/vit-base-patch16-224").to(device).eval()
    print(f"  ✓ ViT    ({device})")
    return model, processor

def load_deepsort_yolo():
    from ultralytics import YOLO
    from deep_sort_realtime.deepsort_tracker import DeepSort
    detector = YOLO("yolov8n.pt")
    tracker  = DeepSort(max_age=30, n_init=3)
    print(f"  ✓ YOLO + DeepSORT")
    return detector, tracker


# ─── Inférence frame par frame ───────────────────────────────────────────────

def raft_flow(model, Padder, bgr1, bgr2, device, use_amp, iters):
    def to_t(bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2,0,1).float()[None]
        return t.pin_memory().to(device, non_blocking=True) if device.type=="cuda" else t.to(device)
    t1, t2 = to_t(bgr1), to_t(bgr2)
    padder = Padder(t1.shape)
    t1, t2 = padder.pad(t1, t2)
    ctx = torch.cuda.amp.autocast() if use_amp else torch.amp.autocast("cpu", enabled=False)
    with torch.no_grad(), ctx:
        _, flow = model(t1, t2, iters=iters, test_mode=True)
    flow = padder.unpad(flow)
    return flow[0].float().permute(1,2,0).cpu().numpy()  # (H, W, 2)

def midas_depth(model, transform, bgr, device, W, H, use_amp):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t   = transform(rgb)
    if t.dim() == 3: t = t.unsqueeze(0)
    if device.type == "cuda": t = t.pin_memory()
    t = t.to(device, non_blocking=True)
    ctx = torch.cuda.amp.autocast() if use_amp else torch.amp.autocast("cpu", enabled=False)
    with torch.no_grad(), ctx:
        pred = model(t)
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1).float(), size=(H, W),
            mode="bicubic", align_corners=False).squeeze()
    d = pred.cpu().numpy()
    d = (d - d.min()) / (d.max() - d.min() + 1e-8)
    return d  # (H, W) float32 in [0,1]

def vit_cls(model, processor, bgr, device, use_amp):
    rgb    = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    inputs = processor(images=rgb, return_tensors="pt")
    if device.type == "cuda":
        inputs = {k: v.pin_memory() for k, v in inputs.items()}
    inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
    ctx = torch.cuda.amp.autocast() if use_amp else torch.amp.autocast("cpu", enabled=False)
    with torch.no_grad(), ctx:
        out = model(**inputs)
    return out.last_hidden_state[0, 0].float().cpu().numpy()  # (768,)

def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


# ─── Dessin de la feature bar ─────────────────────────────────────────────────

BAR_H   = 6    # hauteur d'une barre
BAR_GAP = 3    # espace entre barres
BAR_PAD = 5    # padding intérieur

def draw_feature_bars(frame, x1, y1, x2, y2, raft_v, depth_v, vit_v, tid):
    """
    Dessine 3 barres horizontales au-dessus de la bbox :
      Rouge : RAFT magnitude normalisée
      Bleu  : MiDaS depth
      Vert  : ViT similarity
    """
    bw    = max(x2 - x1, 60)
    total = (BAR_H + BAR_GAP) * 3 + BAR_GAP
    by2   = y1 - 2
    by1   = by2 - total

    # Fond semi-transparent
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, max(0, by1-2)), (x1+bw, by2+2), (20,20,28), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    vals   = [raft_v, depth_v, vit_v]
    colors = [(60, 60, 220), (180, 80, 20), (40, 180, 80)]   # BGR: rouge, bleu, vert
    labels = ["R", "D", "V"]

    for i, (v, color, lbl) in enumerate(zip(vals, colors, labels)):
        by = max(0, by1 + BAR_GAP + i * (BAR_H + BAR_GAP))
        # Fond de barre
        cv2.rectangle(frame, (x1+BAR_PAD, by), (x1+bw-BAR_PAD, by+BAR_H), (40,40,50), -1)
        # Remplissage
        fill_w = int((bw - 2*BAR_PAD) * np.clip(v, 0, 1))
        if fill_w > 0:
            cv2.rectangle(frame, (x1+BAR_PAD, by),
                          (x1+BAR_PAD+fill_w, by+BAR_H), color, -1)
        # Label
        put(frame, lbl, x1+1, by+BAR_H, scale=0.28, color=(160,160,170))

    # Valeurs numériques
    put(frame, f"R:{raft_v:.2f} D:{depth_v:.2f} V:{vit_v:.2f}",
        x1+BAR_PAD, by2-2, scale=0.32, color=(150,150,160))


# ─── Normalisation en ligne (running stats) ──────────────────────────────────

class RunningNorm:
    """Normalise une valeur en ligne via mean/std sur les N dernières valeurs."""
    def __init__(self, window=60):
        self.buf = []
        self.window = window

    def __call__(self, v):
        self.buf.append(v)
        if len(self.buf) > self.window:
            self.buf.pop(0)
        arr = np.array(self.buf)
        mn, mx = arr.min(), arr.max()
        if mx - mn < 1e-6: return 0.5
        return float((v - mn) / (mx - mn))


# ─── Pipeline principal ───────────────────────────────────────────────────────

def run(args):
    VIDEO  = Path(args.video)
    OUT    = Path(args.output_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    W, H   = args.width, args.height

    device = torch.device(
        args.device if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = args.amp and device.type == "cuda"

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
        print(f"  GPU : {torch.cuda.get_device_name(device)}")

    # Chargement des modèles
    print("\n  Chargement des modèles...")
    raft_model, Padder = load_raft(args.raft_dir, args.weights, device)
    midas_model, midas_tf = load_midas(device)
    vit_model, vit_proc  = load_vit(device)
    detector, tracker    = load_deepsort_yolo()

    # Vidéo
    cap = cv2.VideoCapture(str(VIDEO))
    assert cap.isOpened()
    fps_src = cap.get(cv2.CAP_PROP_FPS)
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    N       = min(total, args.max_frames) if args.max_frames else total
    fps_out = args.fps_out

    print(f"\n  Vidéo  : {VIDEO.name}  ({N} frames @ {fps_src:.0f}fps)")
    print(f"  Sortie : {OUT}/\n")

    # Writers
    w_fused = make_writer(OUT / "fusion_annotee.mp4",    fps_out, W,   H)
    w_midas = make_writer(OUT / "midas_separation.mp4",  fps_out, W*2, H)

    # Lecture frame initiale
    ret, prev_bgr = cap.read()
    prev_bgr = cv2.resize(prev_bgr, (W, H))
    prev_cls = vit_cls(vit_model, vit_proc, prev_bgr, device, use_amp)

    # Normalizers en ligne par objet {tid: RunningNorm}
    norm_raft  = {}
    norm_depth = {}
    norm_vit   = {}

    # Historique des trajectoires {tid: [(x,y,z), ...]}
    trajectories = {}
    TRAIL = 60

    # Stockage pour la figure finale
    history = {}   # {tid: {frames, raft, depth, vit}}

    print("  Traitement frame par frame...")
    for fi in range(N - 1):
        ret, curr_bgr = cap.read()
        if not ret: break
        curr_bgr = cv2.resize(curr_bgr, (W, H))

        # ── Inférences ────────────────────────────────────────────────────
        flow       = raft_flow(raft_model, Padder, prev_bgr, curr_bgr,
                                device, use_amp, args.iters)
        depth_map  = midas_depth(midas_model, midas_tf, curr_bgr,
                                  device, W, H, use_amp)
        curr_cls   = vit_cls(vit_model, vit_proc, curr_bgr, device, use_amp)
        vit_global = cosine_sim(prev_cls, curr_cls)

        # ── Détection + tracking DeepSORT ─────────────────────────────────
        results    = detector(curr_bgr, conf=0.35, verbose=False)[0]
        detections = []
        for box in results.boxes:
            x1,y1,x2,y2 = (int(v) for v in box.xyxy[0].tolist())
            detections.append(([x1,y1,x2-x1,y2-y1], float(box.conf[0]), int(box.cls[0])))
        tracks = tracker.update_tracks(detections, frame=curr_bgr)

        # ── Rendu fusion annotée ───────────────────────────────────────────
        fused_frame = curr_bgr.copy()

        for track in tracks:
            if not track.is_confirmed(): continue
            tid = track.track_id
            x1,y1,x2,y2 = (int(v) for v in track.to_ltrb())
            x1,y1 = max(0,x1), max(0,y1)
            x2,y2 = min(W,x2), min(H,y2)
            if x2 <= x1 or y2 <= y1: continue

            # Features brutes dans la bbox
            roi_flow  = flow[y1:y2, x1:x2]
            mag       = float(np.mean(np.sqrt(roi_flow[...,0]**2 + roi_flow[...,1]**2))) \
                        if roi_flow.size else 0.0
            depth_val = float(depth_map[y1:y2, x1:x2].mean()) if (y2>y1 and x2>x1) else 0.5

            # Normalisation en ligne
            if tid not in norm_raft:
                norm_raft[tid]  = RunningNorm()
                norm_depth[tid] = RunningNorm()
                norm_vit[tid]   = RunningNorm()
            raft_n  = norm_raft[tid](mag)
            depth_n = norm_depth[tid](depth_val)
            vit_n   = norm_vit[tid](vit_global)

            # Stockage historique
            if tid not in history:
                history[tid] = {"frames":[], "raft":[], "depth":[], "vit":[]}
            history[tid]["frames"].append(fi)
            history[tid]["raft"].append(raft_n)
            history[tid]["depth"].append(depth_n)
            history[tid]["vit"].append(vit_n)

            # Trajectoire
            cx, cy = (x1+x2)//2, (y1+y2)//2
            if tid not in trajectories: trajectories[tid] = []
            trajectories[tid].append((cx, cy, depth_val))

            col = id_color(tid)

            # Bbox
            cv2.rectangle(fused_frame, (x1,y1), (x2,y2), col, 2)
            put(fused_frame, f"ID {tid}", x1+4, y1+14, scale=0.45, color=col)

            # Feature bars
            draw_feature_bars(fused_frame, x1, y1, x2, y2, raft_n, depth_n, vit_n, tid)

            # Trajectoire colorée par profondeur
            trail = trajectories[tid][-TRAIL:]
            for k in range(1, len(trail)):
                a     = trail[k-1]; b = trail[k]
                t_col = depth_to_bgr((a[2]+b[2])/2)
                cv2.line(fused_frame, (a[0],a[1]), (b[0],b[1]), t_col, 2)
            cv2.circle(fused_frame, (cx,cy), 4, depth_to_bgr(depth_val), -1)

        # Légende
        _draw_legend(fused_frame, W, H)

        w_fused.write(fused_frame)

        # ── Rendu MiDaS séparation ────────────────────────────────────────
        w_midas.write(_midas_sbs(curr_bgr, depth_map, tracks, W, H))

        prev_bgr = curr_bgr
        prev_cls = curr_cls
        progress(fi, N-1, f"{len(tracks)} tracks")

        if device.type == "cuda" and fi % 50 == 0:
            torch.cuda.empty_cache()

    cap.release()
    w_fused.release()
    w_midas.release()

    # ── Figure récapitulative ─────────────────────────────────────────────
    _save_recap(history, fps_src, OUT / "fusion_recap.png")

    print(f"\n  Fichiers :")
    for f in sorted(OUT.iterdir()):
        print(f"    {f.name:<35} {f.stat().st_size/1e6:.1f} MB")


# ─── Dessin légende ───────────────────────────────────────────────────────────

def _draw_legend(frame, W, H):
    items = [
        ((60,  60, 220), "RAFT  (mouvement)"),
        ((180, 80,  20), "MiDaS (profondeur)"),
        ((40, 180,  80), "ViT   (apparence)"),
    ]
    bx, by = 8, H - 58
    cv2.rectangle(frame, (bx-3, by-3), (bx+160, by+52), (18,18,24), -1)
    for i, (color, text) in enumerate(items):
        y = by + 2 + i * 17
        cv2.rectangle(frame, (bx, y), (bx+12, y+10), color, -1)
        put(frame, text, bx+16, y+10, scale=0.38, color=(180,180,190))


# ─── MiDaS side-by-side ──────────────────────────────────────────────────────

def _midas_sbs(bgr, depth_map, tracks, W, H):
    # Droite : depth colorée + bbox colorées par profondeur
    d_norm = (depth_map * 255).astype(np.uint8)
    d_col  = cv2.applyColorMap(d_norm, cv2.COLORMAP_PLASMA)
    right  = cv2.addWeighted(bgr, 0.35, d_col, 0.65, 0)

    for track in tracks:
        if not track.is_confirmed(): continue
        x1,y1,x2,y2 = (int(v) for v in track.to_ltrb())
        x1,y1 = max(0,x1), max(0,y1)
        x2,y2 = min(W,x2), min(H,y2)
        if x2 <= x1 or y2 <= y1: continue
        dv  = float(depth_map[y1:y2, x1:x2].mean())
        col = depth_to_bgr(dv)
        cv2.rectangle(right, (x1,y1), (x2,y2), col, 2)
        put(right, f"z={dv:.2f}", x1+4, y1+14, scale=0.45, color=col)

    left = bgr.copy()
    # Bbox simples sur l'original
    for track in tracks:
        if not track.is_confirmed(): continue
        x1,y1,x2,y2 = (int(v) for v in track.to_ltrb())
        cv2.rectangle(left, (x1,y1), (x2,y2), (80,80,90), 1)

    put(left,  "Original",                          10, 22, scale=0.55, color=(160,160,170))
    put(right, "MiDaS — profondeur relative",       10, 22, scale=0.55, color=(160,160,170))

    combined = np.hstack([left, right])
    cv2.line(combined, (W, 0), (W, H), (40,40,52), 2)
    return combined


# ─── Figure récapitulative ────────────────────────────────────────────────────

def _save_recap(history, fps, output_path):
    if not history:
        return
    tids = list(history.keys())
    n    = len(tids)
    fig, axes = plt.subplots(n, 3, figsize=(14, 3.2*max(n,1)), squeeze=False)
    fig.patch.set_facecolor("#0d0d12")

    SIGNAL_LABELS = ["RAFT magnitude", "MiDaS profondeur", "ViT similarité"]
    SIGNAL_COLORS = ["#E05050", "#5090E0", "#50C878"]
    SIGNAL_KEYS   = ["raft", "depth", "vit"]

    for row, tid in enumerate(tids):
        d   = history[tid]
        t   = np.array(d["frames"]) / fps

        for col, (key, label, color) in enumerate(zip(SIGNAL_KEYS, SIGNAL_LABELS, SIGNAL_COLORS)):
            ax  = axes[row, col]
            sig = np.array(d[key], dtype=np.float32)

            # Lissage
            if len(sig) > 11:
                wl = min(11, len(sig) if len(sig)%2==1 else len(sig)-1)
                sig = savgol_filter(sig, wl, 2)

            ax.fill_between(t, sig, alpha=0.18, color=color)
            ax.plot(t, sig, color=color, linewidth=1.2)
            ax.set_facecolor("#0d0d12")
            ax.tick_params(colors="#606070", labelsize=6)
            for spine in ax.spines.values(): spine.set_color("#252535")
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlabel("Temps (s)", fontsize=6, color="#808090")
            if col == 0:
                ax.set_ylabel(f"ID {tid}", fontsize=7, color="#c0c0d0")
            ax.set_title(label, fontsize=8, color="#c0c0d0", pad=4)

    plt.suptitle("Vecteur de features fusionné par objet DeepSORT\n"
                 "RAFT (mouvement)  ·  MiDaS (profondeur)  ·  ViT (stabilité apparence)",
                 fontsize=10, color="#d0d0e0", y=1.01)
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight",
                facecolor="#0d0d12")
    plt.close()
    print(f"  ✓ {output_path.name}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--output-dir", default="outputs_fusion")
    p.add_argument("--raft-dir",   default="RAFT")
    p.add_argument("--weights",    default="RAFT/models/raft-sintel.pth")
    p.add_argument("--width",      type=int,   default=640)
    p.add_argument("--height",     type=int,   default=360)
    p.add_argument("--fps-out",    type=int,   default=30)
    p.add_argument("--max-frames", type=int,   default=0)
    p.add_argument("--iters",      type=int,   default=20)
    p.add_argument("--device",     default=None)
    p.add_argument("--amp",        action="store_true")
    p.add_argument("--vit-batch",  type=int,   default=8)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
