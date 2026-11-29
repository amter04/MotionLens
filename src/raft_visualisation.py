#!/usr/bin/env python3
"""
raft_visualisation.py — Visualisation des 4 étapes internes de RAFT

Pour chaque paire de frames (t, t+1), génère une vidéo 2×2 :
  ┌─────────────────────────────────┐
  │  1. ResNet features (t)         │  2. Volume corrélation 4D (slice) │
  ├─────────────────────────────────┤─────────────────────────────────── │
  │  3. GRU — 12 itérations live    │  4. Flux final (subpixel)          │
  └─────────────────────────────────┴────────────────────────────────────┘

Usage :
  python raft_visualisation.py <video> [options]

Options :
  --output     PATH   (défaut: outputs/raft_stages.mp4)
  --raft-dir   DIR    (défaut: RAFT/)
  --weights    PATH   (défaut: RAFT/models/raft-sintel.pth)
  --width      INT    Largeur d'un panneau (défaut: 320)
  --height     INT    Hauteur d'un panneau (défaut: 240)
  --fps        INT    (défaut: 15)
  --max-pairs  INT    Nombre de paires à traiter (défaut: 60)
  --iters      INT    Itérations GRU RAFT (défaut: 12)
  --device     STR    cuda / cpu
"""

import argparse, sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─── Helpers visuels ─────────────────────────────────────────────────────────

BG    = (12, 12, 16)
WHITE = (230, 230, 230)
GREY  = (80, 80, 90)
FONT  = cv2.FONT_HERSHEY_DUPLEX

def label(img, text, y_offset=22):
    cv2.putText(img, text, (10, y_offset), FONT, 0.52, GREY, 1, cv2.LINE_AA)

def blank(W, H):
    return np.full((H, W, 3), BG, dtype=np.uint8)

def assemble_2x2(tl, tr, bl, br, W, H, sep=2):
    """Assemble 4 panneaux W×H en grille 2×2 avec séparateurs."""
    full_w = W * 2 + sep
    full_h = H * 2 + sep
    canvas = np.full((full_h, full_w, 3), (35, 35, 45), dtype=np.uint8)
    canvas[0      :H,       0      :W      ] = cv2.resize(tl, (W, H))
    canvas[0      :H,       W+sep  :full_w ] = cv2.resize(tr, (W, H))
    canvas[H+sep  :full_h,  0      :W      ] = cv2.resize(bl, (W, H))
    canvas[H+sep  :full_h,  W+sep  :full_w ] = cv2.resize(br, (W, H))
    return canvas


# ─── 1. Visualisation features ResNet ────────────────────────────────────────

def viz_features(fmap, W, H):
    """
    fmap : tensor (1, C, h, w) — feature map ResNet
    Affiche les 9 premiers canaux en grille 3×3 (magnitude normalisée)
    """
    img = blank(W, H)
    fm  = fmap[0].detach().cpu().float().numpy()   # (C, h, w)
    n   = min(9, fm.shape[0])
    cols = 3; rows = (n + cols - 1) // cols
    cw   = (W - 4) // cols
    ch   = (H - 28) // rows

    for i in range(n):
        ch_map = fm[i]
        ch_norm = cv2.normalize(ch_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        ch_col  = cv2.applyColorMap(ch_norm, cv2.COLORMAP_VIRIDIS)
        ch_col  = cv2.resize(ch_col, (cw - 2, ch - 2))
        r, c    = divmod(i, cols)
        y0 = 26 + r * ch; x0 = 2 + c * cw
        img[y0:y0+ch-2, x0:x0+cw-2] = ch_col

    label(img, "1  ResNet features (9 canaux)")
    return img


# ─── 2. Visualisation volume corrélation 4D ──────────────────────────────────

def viz_corr_volume(corr_pyramid, W, H):
    """
    corr_pyramid : list de tensors (1, h*w, h', w')
    Affiche la slice de corrélation pour le pixel central (frame t)
    à chaque niveau de la pyramide.
    """
    img = blank(W, H)
    n_levels = min(len(corr_pyramid), 4)
    cw = (W - 4) // n_levels
    ch = H - 28

    for lvl in range(n_levels):
        cv_ = corr_pyramid[lvl]           # (1, h*w, h_l, w_l)
        _, hw, hl, wl = cv_.shape
        # Pixel central de la frame t
        center_idx = hw // 2
        slice_map  = cv_[0, center_idx].detach().cpu().float().numpy()  # (hl, wl)
        s_norm     = cv2.normalize(slice_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        s_col      = cv2.applyColorMap(s_norm, cv2.COLORMAP_PLASMA)
        s_col      = cv2.resize(s_col, (cw - 2, ch))
        # Croix marquant la position originale
        cx, cy = (cw-2)//2, ch//2
        cv2.drawMarker(s_col, (cx, cy), (0,230,120), cv2.MARKER_CROSS, 10, 1)
        x0 = 2 + lvl * cw
        img[26:26+ch, x0:x0+cw-2] = s_col

    label(img, "2  Volume corrélation 4D (slice)")
    return img


# ─── 3. Visualisation GRU itératif ───────────────────────────────────────────

def viz_gru_iterations(flow_history, current_iter, W, H):
    """
    flow_history : list[np.ndarray (h, w, 2)] — flux après chaque itération
    Affiche les 4 dernières estimations en grille, + courbe de convergence
    """
    img = blank(W, H)
    n   = len(flow_history)
    if n == 0:
        label(img, f"3  GRU — itération 0/{current_iter}")
        return img

    # Grille des 4 dernières estimations
    show  = flow_history[-min(4, n):]
    cols  = 4; cw = (W - 4) // cols; ch = (H - 48) // 2

    for i, flow in enumerate(show):
        mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
        hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
        hsv[...,0] = ang * 180/np.pi/2
        hsv[...,1] = 255
        hsv[...,2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        f_col = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        f_col = cv2.resize(f_col, (cw-2, ch))
        iter_label = n - len(show) + i + 1
        cv2.putText(f_col, f"it{iter_label}", (3, ch-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,200), 1)
        x0 = 2 + i * cw
        img[26:26+ch, x0:x0+cw-2] = f_col

    # Courbe de convergence (magnitude moyenne par itération)
    if n > 1:
        mags = [float(np.mean(np.sqrt(f[...,0]**2+f[...,1]**2))) for f in flow_history]
        # Normaliser pour le graphe
        graph_y_top = 26 + ch + 4
        graph_h     = H - graph_y_top - 4
        mx = max(mags) if max(mags) > 0 else 1
        pts = []
        for i, m in enumerate(mags):
            x = int(2 + i * (W-4) / max(len(mags)-1, 1))
            y = int(graph_y_top + graph_h - (m/mx) * (graph_h-4))
            pts.append((x, y))
        for i in range(1, len(pts)):
            alpha = i / len(pts)
            c = (0, int(120 + 110*alpha), int(100 * (1-alpha)))
            cv2.line(img, pts[i-1], pts[i], c, 1)
        if pts:
            cv2.circle(img, pts[-1], 3, (0, 230, 120), -1)
        cv2.putText(img, "convergence →", (4, H-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, GREY, 1)

    label(img, f"3  GRU — {n}/{current_iter} itérations")
    return img


# ─── 4. Visualisation flux final (subpixel) ──────────────────────────────────

def viz_final_flow(flow, original_frame, W, H):
    """
    flow           : np.ndarray (h, w, 2) float32
    original_frame : np.ndarray (H_orig, W_orig, 3) BGR uint8
    Gauche = flux HSV   |   Droite = magnitude avec vecteurs
    """
    img = blank(W, H)
    half = (W - 2) // 2

    # Gauche : HSV
    mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
    hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
    hsv[...,0] = ang * 180/np.pi/2
    hsv[...,1] = 255
    hsv[...,2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    flow_col = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    img[26:H, 0:half] = cv2.resize(flow_col, (half, H-26))

    # Droite : original + vecteurs subpixel (step=10)
    right = cv2.resize(original_frame, (half, H-26)).copy()
    h_r, w_r = right.shape[:2]
    fh, fw   = flow.shape[:2]
    sx, sy   = fw / w_r, fh / h_r
    step = max(8, w_r // 20)
    for y in range(0, h_r, step):
        for x in range(0, w_r, step):
            fx, fy = int(x * sx), int(y * sy)
            if fx < fw and fy < fh:
                dx, dy = flow[fy, fx]
                m = np.sqrt(dx*dx + dy*dy)
                if m > 0.3:   # sous-pixel : seuil bas
                    scale = min(8.0, 3.0 + m * 0.5)
                    ex, ey = int(x + dx * scale), int(y + dy * scale)
                    ex     = max(0, min(w_r-1, ex))
                    ey     = max(0, min(h_r-1, ey))
                    brightness = min(255, int(60 + m * 15))
                    c = (0, brightness, min(255, brightness + 80))
                    cv2.arrowedLine(right, (x,y), (ex,ey), c, 1, tipLength=0.5)
    img[26:H, half+2:W] = right

    # Statistiques subpixel
    sub_ratio = float(np.mean(mag < 1.0)) * 100
    cv2.putText(img, f"sous-pixel : {sub_ratio:.0f}%",
                (W - 130, H - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, GREY, 1)

    label(img, "4  Flux final (précision subpixel)")
    return img


# ─── Chargement RAFT avec hooks pour intercepter les internals ───────────────

class RAFTInspector:
    """Charge RAFT et installe des hooks pour capturer les activations internes."""

    def __init__(self, raft_dir, weights, device):
        import argparse as _ap
        sys.path.insert(0, str(Path(raft_dir) / "core"))
        from raft import RAFT
        from utils.utils import InputPadder

        args   = _ap.Namespace(small=False, mixed_precision=False, alternate_corr=False)
        model  = RAFT(args)
        w      = torch.load(weights, map_location=device, weights_only=True)
        w      = {k.replace("module.", ""): v for k, v in w.items()}
        model.load_state_dict(w)
        self.model   = model.to(device).eval()
        self.Padder  = InputPadder
        self.device  = device

        # Stockage des activations
        self.fmap1   = None    # features frame t
        self.corr_pyramid = [] # volume corrélation
        self.flow_iters   = [] # flux après chaque GRU

        self._install_hooks()

    def _install_hooks(self):
        """Hook sur l'encodeur et le volume de corrélation."""
        def hook_fmap(module, inp, out):
            self.fmap1 = out.detach() if isinstance(out, torch.Tensor) else out[0].detach()
        # Hook sur la sortie du premier passage d'encodage (fnet)
        self.model.fnet.register_forward_hook(hook_fmap)

        # Hook sur CorrBlock (si présent) pour intercepter le volume 4D
        # On intercepte la première corrélation construite
        try:
            from corr import CorrBlock
            orig_init = CorrBlock.__init__
            inspector = self
            def patched_init(self_cb, fmap1, fmap2, num_levels=4, radius=4):
                orig_init(self_cb, fmap1, fmap2, num_levels, radius)
                inspector.corr_pyramid = [
                    l.detach() for l in self_cb.corr_pyramid
                ] if hasattr(self_cb, "corr_pyramid") else []
            CorrBlock.__init__ = patched_init
        except Exception:
            pass   # module optionnel

    def run(self, bgr1, bgr2, iters=12):
        """
        Retourne :
          fmap1        : tensor features frame t
          corr_pyramid : liste de tensors corrélation
          flow_history : liste de flux np à chaque itération GRU
          flow_final   : flux final np (H, W, 2)
        """
        def to_t(bgr):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return torch.from_numpy(rgb).permute(2,0,1).float()[None].to(self.device)

        t1, t2  = to_t(bgr1), to_t(bgr2)
        padder  = self.Padder(t1.shape)
        t1p, t2p = padder.pad(t1, t2)

        self.flow_iters = []

        # Patch de la méthode update pour enregistrer chaque itération GRU
        net      = self.model
        orig_update = None

        try:
            # RAFT enregistre les flux intermédiaires dans flow_predictions
            with torch.no_grad():
                flow_preds = net(t1p, t2p, iters=iters, test_mode=False)
            # flow_preds est une liste de tensors (1, 2, H, W)
            if isinstance(flow_preds, (list, tuple)):
                for fp in flow_preds:
                    f = padder.unpad(fp)
                    self.flow_iters.append(f[0].permute(1,2,0).cpu().numpy())
                flow_final_t = flow_preds[-1]
            else:
                flow_final_t = flow_preds

            flow_final = padder.unpad(flow_final_t)
            flow_final_np = flow_final[0].permute(1,2,0).cpu().numpy()
        except Exception:
            # Fallback test_mode=True
            with torch.no_grad():
                _, flow_final_t = net(t1p, t2p, iters=iters, test_mode=True)
            flow_final_t = padder.unpad(flow_final_t)
            flow_final_np = flow_final_t[0].permute(1,2,0).cpu().numpy()
            self.flow_iters = [flow_final_np]

        return self.fmap1, self.corr_pyramid, self.flow_iters, flow_final_np


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--output",    default="outputs/raft_stages.mp4")
    p.add_argument("--raft-dir",  default="RAFT")
    p.add_argument("--weights",   default="RAFT/models/raft-sintel.pth")
    p.add_argument("--width",     type=int, default=320)
    p.add_argument("--height",    type=int, default=240)
    p.add_argument("--fps",       type=int, default=15)
    p.add_argument("--max-pairs", type=int, default=60)
    p.add_argument("--iters",     type=int, default=12)
    p.add_argument("--device",    default=None)
    return p.parse_args()


def main():
    args   = parse_args()
    DEVICE = torch.device(args.device if args.device
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    OUT    = Path(args.output)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    W, H   = args.width, args.height
    SEP    = 2
    FULL_W = W * 2 + SEP
    FULL_H = H * 2 + SEP

    print(f"\n  Vidéo   : {args.video}")
    print(f"  Device  : {DEVICE}")
    print(f"  Sortie  : {OUT}  ({FULL_W}×{FULL_H})\n")

    # Chargement RAFT
    inspector = RAFTInspector(args.raft_dir, args.weights, DEVICE)
    print("  ✓ RAFT chargé\n")

    # Chargement vidéo
    cap = cv2.VideoCapture(str(args.video))
    assert cap.isOpened()
    fps_src = cap.get(cv2.CAP_PROP_FPS)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT), fourcc, args.fps, (FULL_W, FULL_H))
    assert writer.isOpened()

    ret, prev = cap.read(); prev = cv2.resize(prev, (W*2, H*2))
    pair_idx  = 0

    print(f"  Traitement de {args.max_pairs} paires...")
    while pair_idx < args.max_pairs:
        ret, curr = cap.read()
        if not ret: break
        curr = cv2.resize(curr, (W*2, H*2))

        fmap, corr_pyr, flow_hist, flow_final = inspector.run(prev, curr, args.iters)

        # Panneau 1 — features ResNet
        p1 = viz_features(fmap, W, H) if fmap is not None \
             else blank(W, H)

        # Panneau 2 — corrélation 4D
        p2 = viz_corr_volume(corr_pyr, W, H) if corr_pyr \
             else blank(W, H)

        # Panneau 3 — itérations GRU
        p3 = viz_gru_iterations(flow_hist, args.iters, W, H)

        # Panneau 4 — flux final subpixel
        p4 = viz_final_flow(flow_final, curr, W, H)

        frame = assemble_2x2(p1, p2, p3, p4, W, H, SEP)
        writer.write(frame)

        pair_idx += 1
        if pair_idx % 10 == 0 or pair_idx == args.max_pairs:
            pct = int(100 * pair_idx / args.max_pairs)
            print(f"  [{('█'*(pct//5)).ljust(20,'░')}] {pct}%  ({pair_idx}/{args.max_pairs})", end="\r")

        prev = curr

    print(f"\n\n  ✓ {OUT}  ({OUT.stat().st_size/1e6:.1f} MB)\n")
    cap.release(); writer.release()


if __name__ == "__main__":
    main()
