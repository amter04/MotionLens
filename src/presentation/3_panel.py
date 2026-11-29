#!/usr/bin/env python3
"""
3_panel.py — Vidéo 3 panneaux côte à côte, titres seuls

Layout (W × H) :
  ┌──────────────┬──────────────┬──────────────┐
  │  Farneback   │   CSRT/KCF   │    Baseline  │
  │   (vidéo)    │   (vidéo)    │   (vidéo)    │
  ├──────────────┼──────────────┼──────────────┤
  │     RAFT     │     ViT      │    MiDaS     │
  │   (vidéo)    │   (vidéo)    │   (vidéo)    │
  └──────────────┴──────────────┴──────────────┘

Chaque panneau = titre centré (petite typo, subtil) + vidéo plein cadre.
Séparateur fin entre les panneaux. C'est tout.

Usage :
  python 3_panel.py [options]

Options :
  --farneback  PATH   (défaut: outputs/farneback_side_by_side.mp4)
  --raft       PATH   (défaut: outputs/raft_side_by_side.mp4)
  --tracker    PATH   (défaut: outputs/resultat_deepsort.mp4)
  --vit-midas  PATH   (défaut: outputs/resultat_3d.mp4)
  --output     PATH   (défaut: outputs/3panel.mp4)
  --fps        INT    (défaut: 30)
  --max-frames INT    (défaut: 0 = tout)
  --width      INT    (défaut: 1920)
  --height     INT    (défaut: 1080)
"""

import argparse
from pathlib import Path
import cv2
import numpy as np

# ─── Palette ──────────────────────────────────────────────────────────────────
BG        = (12, 12, 16)
SEP       = (38, 38, 50)
TITLE_CL  = (130, 130, 140)   # classique — gris froid
TITLE_DL  = (90,  210, 150)   # deep learning — vert

TITLE_H   = 36    # px — hauteur réservée au titre
SEP_PX    = 2     # épaisseur séparateurs

PANELS = [
    # (label_top, label_bottom, is_sbs_right_top, is_sbs_right_bottom)
    # is_sbs_right : la source est une vidéo side-by-side → prendre la moitié droite
    {"top": "Farneback",   "bot": "RAFT",  "src_top": "fb_right",  "src_bot": "raft_right"},
    {"top": "CSRT / KCF",  "bot": "ViT",   "src_top": "tracker",   "src_bot": "vit"},
    {"top": "2D",          "bot": "MiDaS", "src_top": "fb_left",   "src_bot": "vit"},
]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def put_centered(img, text, cx, cy, scale, color, thickness=1):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)
    cv2.putText(img, text,
                (cx - tw // 2, cy + th // 2),
                cv2.FONT_HERSHEY_DUPLEX, scale, color, thickness, cv2.LINE_AA)


class Src:
    def __init__(self, path):
        self.cap = None
        self.ok  = False
        if path and Path(path).exists():
            self.cap = cv2.VideoCapture(str(path))
            self.ok  = self.cap.isOpened()
            n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.ok else 0
            status = f"{n} frames" if self.ok else "ERREUR"
            print(f"  {'✓' if self.ok else '✗'}  {Path(path).name}  ({status})")
        else:
            print(f"  ✗  {path}  (introuvable)")

    def read(self):
        if not self.ok:
            return None
        ret, f = self.cap.read()
        if not ret:                          # rebouclage
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, f = self.cap.read()
        return f if ret else None

    def seek(self, pos):
        """Positionne la source sur la frame pos (modulo total)."""
        if not self.ok:
            return
        target = pos % max(self.total, 1)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)

    @property
    def total(self):
        return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.ok else 0

    def release(self):
        if self.cap: self.cap.release()


def half(frame, side):
    if frame is None: return None
    w = frame.shape[1] // 2
    return frame[:, :w] if side == "left" else frame[:, w:]


def placeholder(w, h):
    img = np.full((h, w, 3), BG, dtype=np.uint8)
    put_centered(img, "—", w // 2, h // 2, 0.7, SEP)
    return img


# ─── Composition ──────────────────────────────────────────────────────────────

def compose(W, H, panel_frames, fade_a=1.0):
    """
    panel_frames : list of 6 images (top-left, top-mid, top-right,
                                      bot-left, bot-mid, bot-right)
    """
    canvas = np.full((H, W, 3), BG, dtype=np.uint8)

    n      = 3
    pw     = (W - SEP_PX * (n - 1)) // n        # largeur d'un panneau
    ph     = (H - SEP_PX) // 2                   # hauteur d'une ligne
    vid_h  = ph - TITLE_H                         # hauteur vidéo nette

    for col in range(n):
        x0 = col * (pw + SEP_PX)

        for row in range(2):
            idx   = row * n + col
            frame = panel_frames[idx]
            label = PANELS[col]["top"] if row == 0 else PANELS[col]["bot"]
            color = TITLE_CL           if row == 0 else TITLE_DL

            y0 = row * (ph + SEP_PX)
            y_title_cy = y0 + TITLE_H // 2
            y_vid_top  = y0 + TITLE_H
            y_vid_bot  = y_vid_top + vid_h

            # Titre centré
            put_centered(canvas, label, x0 + pw // 2, y_title_cy,
                         scale=0.65, color=color, thickness=1)

            # Vidéo
            if frame is not None:
                resized = cv2.resize(frame, (pw, vid_h))
                canvas[y_vid_top:y_vid_bot, x0:x0 + pw] = resized
            else:
                canvas[y_vid_top:y_vid_bot, x0:x0 + pw] = placeholder(pw, vid_h)

        # Séparateur vertical
        if col < n - 1:
            sx = x0 + pw
            cv2.rectangle(canvas, (sx, 0), (sx + SEP_PX, H), SEP, -1)

    # Séparateur horizontal (entre les 2 rangées)
    hy = ph
    cv2.rectangle(canvas, (0, hy), (W, hy + SEP_PX), SEP, -1)

    if fade_a < 1.0:
        canvas = (canvas.astype(np.float32) * np.clip(fade_a, 0, 1)).astype(np.uint8)

    return canvas


# ─── Main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--farneback",  default="outputs/farneback_side_by_side.mp4")
    p.add_argument("--raft",       default="outputs/raft_side_by_side.mp4")
    p.add_argument("--tracker",    default="outputs/resultat_deepsort.mp4")
    p.add_argument("--vit-midas",  default="outputs/resultat_3d.mp4")
    p.add_argument("--output",     default="outputs/3panel.mp4")
    p.add_argument("--fps",        type=int, default=30)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--width",      type=int, default=1920)
    p.add_argument("--height",     type=int, default=1080)
    return p.parse_args()


def main():
    args = parse_args()
    W, H = args.width, args.height
    OUT  = Path(args.output)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n  {W}×{H} @ {args.fps}fps  →  {OUT}\n")

    srcs = {
        "fb":      Src(args.farneback),
        "raft":    Src(args.raft),
        "tracker": Src(args.tracker),
        "vit":     Src(args.vit_midas),
    }

    totals = [s.total for s in srcs.values() if s.total > 0]
    N = min(totals) if totals else 300
    if args.max_frames:
        N = min(N, args.max_frames)

    FADE = min(20, N // 10)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT), fourcc, args.fps, (W, H))
    assert writer.isOpened()

    print(f"\n  Composition : {N} frames...\n")

    for fi in range(N):
        # Seek synchronisé : chaque source est positionnée sur fi % sa_longueur
        # → pas de saut quand une source est plus courte que les autres
        for s in srcs.values():
            s.seek(fi)

        # Lecture unique par source
        fb   = srcs["fb"].read()
        raft = srcs["raft"].read()
        tr   = srcs["tracker"].read()
        vit  = srcs["vit"].read()

        # Découpe après lecture — zéro appel supplémentaire à read()
        fb_right   = half(fb,   "right")   # Farneback HSV
        fb_left    = half(fb,   "left")    # original (2D)
        raft_right = half(raft, "right")   # RAFT HSV

        # 6 panneaux : [top-left, top-mid, top-right, bot-left, bot-mid, bot-right]
        panels = [
            fb_right,    # top-left  : Farneback HSV
            tr,          # top-mid   : CSRT/KCF tracker
            fb_left,     # top-right : 2D original
            raft_right,  # bot-left  : RAFT HSV
            vit,         # bot-mid   : ViT
            vit,         # bot-right : MiDaS
        ]

        alpha = min(fi, N - fi) / max(FADE, 1)
        alpha = alpha * alpha * (3 - 2 * alpha)   # ease in-out

        frame = compose(W, H, panels, fade_a=min(alpha, 1.0))
        writer.write(frame)

        if (fi + 1) % 60 == 0 or fi == N - 1:
            pct = int(100 * (fi + 1) / N)
            bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
            print(f"  [{bar}] {pct}%", end="\r")

    print(f"\n\n  ✓ {OUT}  ({OUT.stat().st_size/1e6:.1f} MB)\n")
    writer.release()
    for s in srcs.values(): s.release()


if __name__ == "__main__":
    main()
