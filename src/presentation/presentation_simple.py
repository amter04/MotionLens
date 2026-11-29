#!/usr/bin/env python3
"""
presentation_simple.py — Vidéo de présentation minimaliste
"Pourquoi on a besoin du deep learning ?"

3 séquences narratives, chacune en 3 temps :
  1. INTRO  (3s) — Question simple + contexte
  2. COMPARE (durée vidéo) — Gauche vs Droite, labels simples
  3. VERDICT (2s) — Une phrase de conclusion

Séquence 1 — "Est-ce que le mouvement est bien détecté ?"
  Gauche : Farneback (classique) | Droite : RAFT (deep learning)

Séquence 2 — "Est-ce que l'objet est bien suivi ?"
  Gauche : Tracker classique    | Droite : ViT Tracker (deep learning)

Séquence 3 — "Est-ce qu'on sait à quelle distance ça se passe ?"
  Gauche : Vidéo originale (pas de profondeur)  | Droite : MiDaS

Usage :
  python presentation_simple.py [options]

Options :
  --farneback  PATH   (défaut: outputs/farneback_side_by_side.mp4)
  --raft       PATH   (défaut: outputs/raft_side_by_side.mp4)
  --tracker    PATH   (défaut: outputs/resultat_deepsort.mp4)
  --vit-midas  PATH   (défaut: outputs/resultat_3d.mp4)
  --output     PATH   (défaut: outputs/presentation_simple.mp4)
  --fps        INT    (défaut: 30)
  --seq-frames INT    Frames de vidéo par séquence (défaut: 150 = 5s @ 30fps)
  --width      INT    (défaut: 1920)
  --height     INT    (défaut: 1080)
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Définition narrative des 3 séquences
# ─────────────────────────────────────────────────────────────────────────────

SEQUENCES = [
    {
        "question"     : "Est-ce que le mouvement\nest bien détecté ?",
        "label_left"   : "Méthode classique",
        "label_right"  : "Deep learning (RAFT)",
        "problem"      : "Aux bords et quand les objets se croisent,\nla méthode classique se trompe.",
        "verdict"      : "Le deep learning voit mieux\nles mouvements complexes.",
        "verdict_color": (80, 220, 140),   # vert
        "src_key"      : ("farneback_right", "raft_right"),
    },
    {
        "question"     : "Est-ce que l'objet est\nbien suivi dans le temps ?",
        "label_left"   : "Tracker classique",
        "label_right"  : "Deep learning (ViT)",
        "problem"      : "Quand l'objet change de forme ou disparaît\nun instant, le tracker classique le perd.",
        "verdict"      : "Le deep learning comprend ce qu'il suit,\npas juste sa couleur.",
        "verdict_color": (80, 220, 140),
        "src_key"      : ("tracker", "vit_midas"),
    },
    {
        "question"     : "Sait-on à quelle distance\nça se passe ?",
        "label_left"   : "Analyse classique",
        "label_right"  : "Deep learning (MiDaS)",
        "problem"      : "Avec une seule caméra, on ne sait pas\nsi quelque chose est loin ou près.",
        "verdict"      : "Le deep learning reconstruit\nla profondeur depuis une seule image.",
        "verdict_color": (80, 220, 140),
        "src_key"      : ("original", "vit_midas"),
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# Palette — ultra-épuré, fond presque noir, deux couleurs max
# ─────────────────────────────────────────────────────────────────────────────

BG        = (14, 14, 18)       # fond quasi-noir
WHITE     = (245, 245, 245)
GREY      = (110, 110, 120)
ACCENT    = (80,  200, 140)    # vert émeraude — uniquement pour le DL / verdict
SEPARATOR = (50,  50,  60)
RED_HINT  = (80,  100, 220)    # pour souligner le problème (bleu-orange en BGR)

FONT      = cv2.FONT_HERSHEY_DUPLEX
FONT_THIN = cv2.FONT_HERSHEY_SIMPLEX


# ─────────────────────────────────────────────────────────────────────────────
# Helpers texte
# ─────────────────────────────────────────────────────────────────────────────

def text_size(text, scale, thickness=1, bold=False):
    f = FONT if bold else FONT_THIN
    (w, h), bl = cv2.getTextSize(text, f, scale, thickness)
    return w, h + bl

def put(img, text, x, y, scale, color, thickness=1, bold=False):
    f = FONT if bold else FONT_THIN
    cv2.putText(img, text, (x, y), f, scale, color, thickness, cv2.LINE_AA)

def put_centered(img, text, cx, y, scale, color, thickness=1, bold=False):
    tw, _ = text_size(text, scale, thickness, bold)
    put(img, text, cx - tw // 2, y, scale, color, thickness, bold)

def put_block(img, text, cx, y_start, scale, color, line_gap=10, thickness=1, bold=False):
    """Affiche un texte multi-lignes centré, retourne y de fin."""
    lines = text.split("\n")
    y = y_start
    for line in lines:
        _, h = text_size(line, scale, thickness, bold)
        put_centered(img, line, cx, y, scale, color, thickness, bold)
        y += h + line_gap
    return y


# ─────────────────────────────────────────────────────────────────────────────
# Couche de base — fond + séparateur central
# ─────────────────────────────────────────────────────────────────────────────

def make_canvas(W, H):
    return np.full((H, W, 3), BG, dtype=np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# Fade helpers
# ─────────────────────────────────────────────────────────────────────────────

def fade(frame, alpha):
    if alpha >= 1.0:
        return frame
    return (frame.astype(np.float32) * np.clip(alpha, 0, 1)).astype(np.uint8)

def ease_in_out(t):
    """t ∈ [0,1] → smooth alpha"""
    return t * t * (3 - 2 * t)


# ─────────────────────────────────────────────────────────────────────────────
# Frames statiques
# ─────────────────────────────────────────────────────────────────────────────

def make_intro_frame(W, H, seq):
    """Écran d'intro : numéro de séquence + question."""
    canvas = make_canvas(W, H)
    cx = W // 2

    # Numéro de séquence (très petit, en haut)
    seq_idx = SEQUENCES.index(seq) + 1
    put_centered(canvas, f"{seq_idx} / {len(SEQUENCES)}",
                 cx, 80, scale=0.65, color=GREY, thickness=1)

    # Ligne de séparation fine
    cv2.line(canvas, (cx - 40, 95), (cx + 40, 95), SEPARATOR, 1, cv2.LINE_AA)

    # Question — grande, centrée, sobre
    put_block(canvas, seq["question"],
              cx, H // 2 - 60,
              scale=1.6, color=WHITE, line_gap=20, thickness=2, bold=True)

    return canvas


def make_verdict_frame(W, H, seq):
    """Écran de conclusion : verdict en vert."""
    canvas = make_canvas(W, H)
    cx = W // 2

    # Check mark
    put_centered(canvas, "✓", cx, H // 2 - 80,
                 scale=3.0, color=seq["verdict_color"], thickness=3, bold=True)

    put_block(canvas, seq["verdict"],
              cx, H // 2,
              scale=1.1, color=WHITE, line_gap=16, thickness=1, bold=False)

    return canvas


def make_problem_overlay(W, H, seq):
    """Bandeau semi-transparent en bas avec le texte-problème."""
    overlay = np.zeros((H, W, 3), dtype=np.uint8)
    bh = 130   # hauteur du bandeau

    # Fond semi-opaque
    cv2.rectangle(overlay, (0, H - bh), (W, H), (10, 10, 15), -1)

    # Texte problème
    put_block(overlay, seq["problem"],
              W // 2, H - bh + 28,
              scale=0.75, color=(200, 200, 210), line_gap=12, thickness=1)

    return overlay, bh


# ─────────────────────────────────────────────────────────────────────────────
# Frame de comparaison
# ─────────────────────────────────────────────────────────────────────────────

TOP_BAR_H    = 56    # hauteur du bandeau labels
BOTTOM_BAR_H = 50    # bandeau bas
SEP_W        = 4     # largeur séparateur central

def make_compare_frame(W, H, left_vid, right_vid, seq, show_problem=False):
    """
    left_vid, right_vid : images BGR quelconques (seront redimensionnées).
    """
    canvas = make_canvas(W, H)
    half   = W // 2

    vid_h  = H - TOP_BAR_H - BOTTOM_BAR_H
    vid_y0 = TOP_BAR_H
    vid_y1 = vid_y0 + vid_h

    # ── Vidéos ───────────────────────────────────────────────────────────
    if left_vid is not None:
        lf = cv2.resize(left_vid,  (half - SEP_W // 2, vid_h))
        canvas[vid_y0:vid_y1, 0:half - SEP_W // 2] = lf
    if right_vid is not None:
        rf = cv2.resize(right_vid, (W - half - SEP_W // 2, vid_h))
        canvas[vid_y0:vid_y1, half + SEP_W // 2:W] = rf

    # ── Séparateur central ───────────────────────────────────────────────
    cv2.line(canvas, (half, 0), (half, H), SEPARATOR, SEP_W, cv2.LINE_AA)

    # ── Labels ───────────────────────────────────────────────────────────
    # Gauche — label classique (gris)
    _draw_label(canvas, seq["label_left"],  0,    half,  classic=True)
    # Droite — label DL (vert)
    _draw_label(canvas, seq["label_right"], half, W,     classic=False)

    # ── Bandeau bas — numéro de séquence ─────────────────────────────────
    by = H - BOTTOM_BAR_H
    cv2.line(canvas, (0, by), (W, by), SEPARATOR, 1, cv2.LINE_AA)
    seq_idx = SEQUENCES.index(seq) + 1
    put_centered(canvas, f"{seq_idx} / {len(SEQUENCES)}",
                 W // 2, by + 32, scale=0.55, color=GREY)

    # ── Overlay problème ─────────────────────────────────────────────────
    if show_problem:
        ov, bh = make_problem_overlay(W, H, seq)
        region = canvas[H - bh:H, :].astype(np.float32)
        ov_r   = ov[H - bh:H, :].astype(np.float32)
        blended = np.clip(region + ov_r * 0.85, 0, 255).astype(np.uint8)
        canvas[H - bh:H, :] = blended

    return canvas


def _draw_label(canvas, text, x0, x1, classic):
    """Bandeau label en haut de chaque panneau."""
    color_bg   = (22, 22, 28)   if classic else (15, 40, 28)
    color_text = GREY           if classic else ACCENT
    cv2.rectangle(canvas, (x0, 0), (x1, TOP_BAR_H), color_bg, -1)
    cx = (x0 + x1) // 2
    put_centered(canvas, text, cx, TOP_BAR_H // 2 + 9,
                 scale=0.9, color=color_text, thickness=1, bold=True)


# ─────────────────────────────────────────────────────────────────────────────
# Lecteur vidéo avec rebouclage
# ─────────────────────────────────────────────────────────────────────────────

class VideoReader:
    def __init__(self, path):
        self.path = path
        self.cap  = None
        self.ok   = False
        if path and Path(path).exists():
            self.cap = cv2.VideoCapture(str(path))
            self.ok  = self.cap.isOpened()
            if self.ok:
                n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                print(f"  ✓  {Path(path).name}  ({n} frames)")
        if not self.ok:
            print(f"  ⚠  {path} — introuvable, panneau vide")

    def read(self):
        if not self.ok:
            return None
        ret, frame = self.cap.read()
        if not ret:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
        return frame if ret else None

    def release(self):
        if self.cap:
            self.cap.release()

    def split_left(self):
        """Lis et retourne la moitié gauche d'une vidéo side-by-side."""
        f = self.read()
        if f is None: return None
        return f[:, :f.shape[1]//2]

    def split_right(self):
        """Lis et retourne la moitié droite d'une vidéo side-by-side."""
        f = self.read()
        if f is None: return None
        return f[:, f.shape[1]//2:]


# ─────────────────────────────────────────────────────────────────────────────
# Rendu d'une séquence complète
# ─────────────────────────────────────────────────────────────────────────────

def render_sequence(writer, W, H, fps, seq, sources, seq_frames):
    FADE  = min(15, seq_frames // 8)
    INTRO = fps * 3         # 3s intro
    OUTRO = fps * 2         # 2s verdict
    PROB_START = seq_frames * 2 // 3   # le texte-problème apparaît aux 2/3

    src_left_key, src_right_key = seq["src_key"]
    src_left  = sources.get(src_left_key)
    src_right = sources.get(src_right_key)

    # ── INTRO ─────────────────────────────────────────────────────────────
    intro_frame = make_intro_frame(W, H, seq)
    for i in range(INTRO):
        alpha = ease_in_out(min(i, INTRO - i) / max(FADE, 1))
        writer.write(fade(intro_frame, alpha))

    # ── COMPARAISON ───────────────────────────────────────────────────────
    for i in range(seq_frames):
        show_problem = i >= PROB_START

        # Lecture des frames selon la clé
        lf = _get_frame(src_left,  src_left_key,  sources)
        rf = _get_frame(src_right, src_right_key, sources)

        frame = make_compare_frame(W, H, lf, rf, seq, show_problem=show_problem)

        # Fade in/out
        alpha = ease_in_out(min(i, seq_frames - i) / max(FADE, 1))
        writer.write(fade(frame, alpha))

    # ── VERDICT ───────────────────────────────────────────────────────────
    verdict_frame = make_verdict_frame(W, H, seq)
    for i in range(OUTRO):
        alpha = ease_in_out(min(i, OUTRO - i) / max(FADE, 1))
        writer.write(fade(verdict_frame, alpha))


def _get_frame(src, key, sources):
    """Extrait la bonne partie de la source selon la clé."""
    if src is None:
        return None
    if key == "farneback_right":
        return src.split_right()
    if key == "raft_right":
        return src.split_right()
    if key == "original":
        # On réutilise le côté gauche de farneback (= original)
        fb = sources.get("farneback_right")
        return fb.split_left() if fb else None
    return src.read()   # tracker, vit_midas


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--farneback",  default="outputs/farneback_side_by_side.mp4")
    p.add_argument("--raft",       default="outputs/raft_side_by_side.mp4")
    p.add_argument("--tracker",    default="outputs/resultat_deepsort.mp4")
    p.add_argument("--vit-midas",  default="outputs/resultat_3d.mp4")
    p.add_argument("--output",     default="outputs/presentation_simple.mp4")
    p.add_argument("--fps",        type=int, default=30)
    p.add_argument("--seq-frames", type=int, default=150,
                   help="Frames de vidéo par séquence de comparaison (défaut: 150 = 5s @ 30fps)")
    p.add_argument("--width",      type=int, default=1920)
    p.add_argument("--height",     type=int, default=1080)
    return p.parse_args()


def main():
    args = parse_args()
    W, H = args.width, args.height
    OUT  = Path(args.output)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    total_est = len(SEQUENCES) * (args.fps * 3 + args.seq_frames + args.fps * 2)
    dur_est   = total_est / args.fps

    print(f"\n{'='*55}")
    print(f"  Sortie     : {OUT}")
    print(f"  Format     : {W}×{H} @ {args.fps}fps")
    print(f"  Durée est. : ~{dur_est:.0f}s  ({len(SEQUENCES)} séquences)")
    print(f"{'='*55}\n")

    # Sources
    sources = {
        "farneback_right": VideoReader(args.farneback),
        "raft_right"     : VideoReader(args.raft),
        "tracker"        : VideoReader(args.tracker),
        "vit_midas"      : VideoReader(args.vit_midas),
    }

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT), fourcc, args.fps, (W, H))
    assert writer.isOpened()

    for i, seq in enumerate(SEQUENCES):
        print(f"\n  ── Séquence {i+1}/{len(SEQUENCES)} : {seq['question'].splitlines()[0]}...")
        render_sequence(writer, W, H, args.fps, seq, sources, args.seq_frames)
        print(f"     ✓ done")

    writer.release()
    for s in sources.values():
        s.release()

    size_mb = OUT.stat().st_size / 1e6
    print(f"\n  ✓ {OUT}  ({size_mb:.1f} MB)\n")


if __name__ == "__main__":
    main()
