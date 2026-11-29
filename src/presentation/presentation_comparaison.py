#!/usr/bin/env python3
"""
presentation_comparaison.py — Vidéo de présentation multi-panneau
"3 limites du pipeline classique → 3 réponses deep learning"

Layout (1920×1080) :
┌─────────────────────────────────────────────────────────────────┐
│  TITRE GLOBAL  (bandeau haut 60px)                              │
├────────────────────────┬────────────────────────────────────────┤
│  PANNEAU 1             │  PANNEAU 2             │  PANNEAU 3    │
│  Farneback             │  CSRT/KCF Tracker      │  2D Baseline  │
│  (flux classique)      │  (tracking classique)  │  (pas de Z)   │
│                        │                        │               │
│  ↓  LIMITE annotée     │  ↓  LIMITE annotée     │  ↓  LIMITE    │
├────────────────────────┼────────────────────────┼───────────────┤
│  RAFT                  │  ViT Tracker           │  MiDaS        │
│  (flux DL)             │  (tracking sémantique) │  (profondeur) │
│                        │                        │               │
│  ↓  GAIN annoté        │  ↓  GAIN annoté        │  ↓  GAIN      │
├────────────────────────┴────────────────────────┴───────────────┤
│  BANDEAU BAS : métriques live (signal magnitude + profondeur Z) │
└─────────────────────────────────────────────────────────────────┘

Pré-requis :
  - outputs/farneback_side_by_side.mp4   (depuis analyse_video.py ou analyse_biomecanique.py)
  - outputs/raft_side_by_side.mp4
  - outputs/resultat_3d.mp4              (ViT + MiDaS overlay)
  - outputs/resultat_deepsort.mp4        (CSRT/KCF fallback si absent)

Usage :
  python presentation_comparaison.py [options]

Options :
  --farneback   PATH   Vidéo Farneback (défaut: outputs/farneback_side_by_side.mp4)
  --raft        PATH   Vidéo RAFT      (défaut: outputs/raft_side_by_side.mp4)
  --tracker     PATH   Vidéo tracker classique (défaut: outputs/resultat_deepsort.mp4)
  --vit-midas   PATH   Vidéo ViT+MiDaS (défaut: outputs/resultat_3d.mp4)
  --output      PATH   Sortie          (défaut: outputs/presentation_comparaison.mp4)
  --width       INT    Largeur totale  (défaut: 1920)
  --height      INT    Hauteur totale  (défaut: 1080)
  --fps         INT    FPS sortie      (défaut: 30)
  --max-frames  INT    Limite frames   (défaut: 0 = tout)
  --title       STR    Titre affiché   (défaut: "Classique vs Deep Learning")
  --font-scale  FLOAT  Échelle texte   (défaut: 0.7)
  --transition  INT    Durée transition fade en frames (défaut: 15)
  --device      STR    cuda / cpu      (pour accélération CUDA si dispo)
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Palette de couleurs (style présentation sombre)
# ─────────────────────────────────────────────────────────────────────────────
C = {
    "bg"        : (18,  18,  28),   # fond très sombre bleu nuit
    "classic"   : (80,  80,  80),   # gris — côté classique
    "dl"        : (0,   200, 120),  # vert émeraude — côté DL
    "limit"     : (0,   80,  220),  # orange vif — marqueur limite (BGR)
    "gain"      : (60,  200,  60),  # vert — marqueur gain
    "white"     : (240, 240, 240),
    "yellow"    : (0,   220, 220),
    "sep"       : (60,  60,  90),   # couleur séparateurs
    "banner_bg" : (10,  10,  20),   # fond bandeau
    "pill_cl"   : (40,  40,  60),   # fond pill classique
    "pill_dl"   : (20,  60,  40),   # fond pill DL
}

# Textes des 3 colonnes
COLUMNS = [
    {
        "title_classic"  : "Farneback",
        "subtitle_classic": "Flux optique dense classique",
        "limit_text"     : "✗  Bords francs & occultations",
        "title_dl"       : "RAFT",
        "subtitle_dl"    : "Recurrent All-Pairs Field Transforms",
        "gain_text"      : "✓  Flux dense précis même aux bords",
    },
    {
        "title_classic"  : "CSRT / KCF",
        "subtitle_classic": "Tracking par corrélation de pixels",
        "limit_text"     : "✗  Changement d'apparence → perte",
        "title_dl"       : "ViT Tracker",
        "subtitle_dl"    : "Vision Transformer — features sémantiques",
        "gain_text"      : "✓  Robuste aux déformations & occultations",
    },
    {
        "title_classic"  : "Métriques 2D",
        "subtitle_classic": "x, y uniquement",
        "limit_text"     : "✗  Pas d'axe Z — profondeur inconnue",
        "title_dl"       : "MiDaS",
        "subtitle_dl"    : "Profondeur monoculaire relative",
        "gain_text"      : "✓  Axe Z reconstruit → trajectoire 3D",
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Utilitaires de dessin
# ─────────────────────────────────────────────────────────────────────────────

def put(img, text, pos, scale=0.65, color=(240,240,240), thickness=1, bold=False):
    if bold:
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_DUPLEX, scale, color, thickness + 1, cv2.LINE_AA)
    else:
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

def put_centered(img, text, cx, y, scale=0.65, color=(240,240,240), thickness=1, bold=False):
    font = cv2.FONT_HERSHEY_DUPLEX if bold else cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = cx - tw // 2
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)

def filled_rect(img, x1, y1, x2, y2, color, alpha=1.0):
    if alpha >= 1.0:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    else:
        overlay = img.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

def rounded_pill(img, x1, y1, x2, y2, color, text, text_color, scale=0.55, alpha=0.85):
    """Dessin d'un bandeau texte semi-transparent."""
    filled_rect(img, x1, y1, x2, y2, color, alpha=alpha)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2 + 6
    put_centered(img, text, cx, cy, scale=scale, color=text_color, thickness=1)

def draw_separator(img, x, y1, y2, color=None):
    c = color or C["sep"]
    cv2.line(img, (x, y1), (x, y2), c, 1, cv2.LINE_AA)

def draw_h_separator(img, y, x1, x2, color=None):
    c = color or C["sep"]
    cv2.line(img, (x1, y), (x2, y), c, 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# Lecture synchronisée de plusieurs vidéos
# ─────────────────────────────────────────────────────────────────────────────

class VideoReader:
    def __init__(self, path, target_w, target_h):
        self.path = path
        self.tw   = target_w
        self.th   = target_h
        self.cap  = None
        self.ok   = False
        self._open()

    def _open(self):
        if self.path and Path(self.path).exists():
            self.cap = cv2.VideoCapture(str(self.path))
            self.ok  = self.cap.isOpened()
            if self.ok:
                print(f"  ✓ {Path(self.path).name}  "
                      f"({int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))} frames)")
        if not self.ok:
            print(f"  ⚠ {self.path} introuvable — panneau vide")

    def read(self):
        """Retourne une frame redimensionnée, ou un placeholder noir."""
        if self.ok:
            ret, frame = self.cap.read()
            if ret:
                return cv2.resize(frame, (self.tw, self.th))
            # fin de vidéo → reboucle
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
            if ret:
                return cv2.resize(frame, (self.tw, self.th))
        return np.full((self.th, self.tw, 3), C["bg"], dtype=np.uint8)

    def release(self):
        if self.cap:
            self.cap.release()

    @property
    def total_frames(self):
        if self.ok:
            return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return 0


# ─────────────────────────────────────────────────────────────────────────────
# Composition d'une frame complète
# ─────────────────────────────────────────────────────────────────────────────

class FrameComposer:
    """
    Construit la frame de présentation 1920×1080 à chaque tick.

    Layout :
      TOP_H     : bandeau titre
      MID_H     : zone vidéo (CLASSIC_H + DIVIDER + DL_H)
      BOTTOM_H  : bandeau métriques live
    """

    TOP_H    = 70
    BOTTOM_H = 60
    LABEL_H  = 38   # hauteur des pills "CLASSIQUE" / "DEEP LEARNING"
    TAG_H    = 32   # hauteur des pills limite/gain

    def __init__(self, W, H, font_scale, title):
        self.W  = W
        self.H  = H
        self.FS = font_scale
        self.title = title

        self.VIDEO_H = H - self.TOP_H - self.BOTTOM_H
        self.HALF_H  = self.VIDEO_H // 2

        # Largeurs des 3 colonnes (pixels)
        self.col_w = [W // 3, W // 3, W - 2 * (W // 3)]
        self.col_x = [0, self.col_w[0], self.col_w[0] + self.col_w[1]]

        # Sous-zones verticales dans chaque moitié
        self.VID_INNER_H = self.HALF_H - self.LABEL_H - self.TAG_H

        # Compteurs live (mis à jour depuis l'extérieur)
        self.metrics = {"frame": 0, "total": 0,
                        "flow_mag_classic": 0.0, "flow_mag_dl": 0.0,
                        "depth_mean": 0.0}

    # ── Méthodes publiques ─────────────────────────────────────────────────

    def compose(self, frames_classic, frames_dl, frame_idx, total_frames, fade_alpha=1.0):
        """
        frames_classic : [farnceback_crop, tracker_classic_crop, baseline_crop]
        frames_dl      : [raft_crop, vit_crop, midas_crop]
        """
        canvas = np.full((self.H, self.W, 3), C["bg"], dtype=np.uint8)

        self._draw_top_banner(canvas, frame_idx, total_frames)
        self._draw_columns(canvas, frames_classic, frames_dl)
        self._draw_bottom_banner(canvas)
        self._draw_separators(canvas)

        # Fade in/out global
        if fade_alpha < 1.0:
            canvas = (canvas.astype(np.float32) * fade_alpha).astype(np.uint8)

        return canvas

    # ── Dessin ─────────────────────────────────────────────────────────────

    def _draw_top_banner(self, canvas, frame_idx, total):
        y1, y2 = 0, self.TOP_H
        filled_rect(canvas, 0, y1, self.W, y2, C["banner_bg"], alpha=1.0)
        draw_h_separator(canvas, y2, 0, self.W, color=(80, 80, 120))

        # Titre centré
        put_centered(canvas, self.title,
                     self.W // 2, y1 + 36,
                     scale=self.FS * 1.3, color=C["white"], thickness=2, bold=True)

        # Sous-titre gauche
        put(canvas, "Pipeline classique  →  Deep Learning",
            (20, y1 + 58), scale=self.FS * 0.7, color=C["classic"])

        # Compteur frame droit
        pct = int(100 * frame_idx / max(total, 1))
        put(canvas, f"frame {frame_idx}/{total}  ({pct}%)",
            (self.W - 200, y1 + 58), scale=self.FS * 0.65, color=C["sep"])

        # Barre de progression
        bar_w = int((self.W - 40) * frame_idx / max(total, 1))
        cv2.rectangle(canvas, (20, y2 - 4), (20 + bar_w, y2 - 1), C["dl"], -1)

    def _draw_columns(self, canvas, frames_classic, frames_dl):
        y_video = self.TOP_H

        for col_i in range(3):
            info  = COLUMNS[col_i]
            cx    = self.col_x[col_i]
            cw    = self.col_w[col_i]

            # ─ Moitié CLASSIQUE ───────────────────────────────────────────
            y_top = y_video

            # Pill "CLASSIQUE"
            filled_rect(canvas, cx, y_top, cx + cw, y_top + self.LABEL_H, C["pill_cl"])
            put_centered(canvas, f"CLASSIQUE  ·  {info['title_classic']}",
                         cx + cw // 2, y_top + 24,
                         scale=self.FS * 0.75, color=C["classic"], bold=True)
            put_centered(canvas, info["subtitle_classic"],
                         cx + cw // 2, y_top + self.LABEL_H - 6,
                         scale=self.FS * 0.55, color=(160, 160, 160))

            # Frame vidéo classique
            vid_y1 = y_top + self.LABEL_H
            vid_y2 = vid_y1 + self.VID_INNER_H
            vid_frame = frames_classic[col_i]
            fw, fh = cw, self.VID_INNER_H
            resized = cv2.resize(vid_frame, (fw, fh))
            canvas[vid_y1:vid_y2, cx:cx+cw] = resized

            # Pill LIMITE
            pill_y1 = vid_y2
            pill_y2 = pill_y1 + self.TAG_H
            rounded_pill(canvas, cx, pill_y1, cx + cw, pill_y2,
                         C["limit"], info["limit_text"],
                         text_color=(220, 220, 220), scale=self.FS * 0.62, alpha=0.92)

            # ─ Divider horizontal entre classique et DL ───────────────────
            div_y = pill_y2
            draw_h_separator(canvas, div_y, cx, cx + cw, color=(100, 100, 140))

            # ─ Moitié DL ──────────────────────────────────────────────────
            # Pill "DEEP LEARNING"
            dl_y_top = div_y
            filled_rect(canvas, cx, dl_y_top, cx + cw, dl_y_top + self.LABEL_H, C["pill_dl"])
            put_centered(canvas, f"DEEP LEARNING  ·  {info['title_dl']}",
                         cx + cw // 2, dl_y_top + 24,
                         scale=self.FS * 0.75, color=C["dl"], bold=True)
            put_centered(canvas, info["subtitle_dl"],
                         cx + cw // 2, dl_y_top + self.LABEL_H - 6,
                         scale=self.FS * 0.55, color=(120, 200, 160))

            # Frame vidéo DL
            dl_vid_y1 = dl_y_top + self.LABEL_H
            dl_vid_y2 = dl_vid_y1 + self.VID_INNER_H
            dl_vid_y2 = min(dl_vid_y2, self.H - self.BOTTOM_H - self.TAG_H)
            dl_fh = dl_vid_y2 - dl_vid_y1
            dl_resized = cv2.resize(frames_dl[col_i], (cw, dl_fh))
            canvas[dl_vid_y1:dl_vid_y2, cx:cx+cw] = dl_resized

            # Pill GAIN
            gain_y1 = dl_vid_y2
            gain_y2 = gain_y1 + self.TAG_H
            gain_y2 = min(gain_y2, self.H - self.BOTTOM_H)
            rounded_pill(canvas, cx, gain_y1, cx + cw, gain_y2,
                         C["gain"], info["gain_text"],
                         text_color=(220, 255, 220), scale=self.FS * 0.62, alpha=0.92)

    def _draw_bottom_banner(self, canvas):
        y1 = self.H - self.BOTTOM_H
        filled_rect(canvas, 0, y1, self.W, self.H, C["banner_bg"], alpha=1.0)
        draw_h_separator(canvas, y1, 0, self.W, color=(80, 80, 120))

        m = self.metrics
        texts = [
            f"Frame : {m['frame']}",
            f"│  Flux Farneback mag : {m['flow_mag_classic']:.3f}",
            f"│  Flux RAFT mag : {m['flow_mag_dl']:.3f}",
            f"│  MiDaS depth Z moy : {m['depth_mean']:.3f}",
        ]
        x = 20
        for t in texts:
            put(canvas, t, (x, y1 + 36), scale=self.FS * 0.65, color=(180, 180, 200))
            (tw, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, self.FS * 0.65, 1)
            x += tw + 20

    def _draw_separators(self, canvas):
        y_start = self.TOP_H
        y_end   = self.H - self.BOTTOM_H
        for col_i in range(1, 3):
            draw_separator(canvas, self.col_x[col_i], y_start, y_end)


# ─────────────────────────────────────────────────────────────────────────────
# Extraction de crops intelligents depuis les vidéos sources
# ─────────────────────────────────────────────────────────────────────────────

def split_sbs(frame, side="right"):
    """Depuis une vidéo side-by-side, extrait le côté gauche ou droit."""
    w = frame.shape[1]
    half = w // 2
    if side == "left":
        return frame[:, :half]
    return frame[:, half:]


def build_placeholder(w, h, text1, text2="", bg=None):
    """Génère une frame noire avec texte centré (pour vidéos manquantes)."""
    bg_color = bg if bg is not None else C["bg"]
    img = np.full((h, w, 3), bg_color, dtype=np.uint8)
    cx, cy = w // 2, h // 2
    put_centered(img, text1, cx, cy - 15, scale=0.7, color=(120, 120, 140), bold=True)
    if text2:
        put_centered(img, text2, cx, cy + 20, scale=0.5, color=(80, 80, 100))
    return img


# ─────────────────────────────────────────────────────────────────────────────
# Signaux live (magnitude flux depuis les frames)
# ─────────────────────────────────────────────────────────────────────────────

def estimate_flow_mag(frame):
    """Magnitude moyenne du champ HSV (encode le flux dans la moitié droite)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray)) / 255.0

def estimate_depth_mean(frame):
    """Luminosité moyenne d'une frame MiDaS (proxy de la profondeur moy.)."""
    return float(np.mean(frame)) / 255.0


# ─────────────────────────────────────────────────────────────────────────────
# Transition fade
# ─────────────────────────────────────────────────────────────────────────────

def fade_alpha(frame_idx, total_frames, fade_frames):
    """Alpha 0→1 au début, 1→0 à la fin."""
    if frame_idx < fade_frames:
        return frame_idx / fade_frames
    if frame_idx > total_frames - fade_frames:
        return (total_frames - frame_idx) / fade_frames
    return 1.0


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Vidéo de présentation multi-panneau")
    p.add_argument("--farneback",  default="outputs/farneback_side_by_side.mp4")
    p.add_argument("--raft",       default="outputs/raft_side_by_side.mp4")
    p.add_argument("--tracker",    default="outputs/resultat_deepsort.mp4")
    p.add_argument("--vit-midas",  default="outputs/resultat_3d.mp4")
    p.add_argument("--output",     default="outputs/presentation_comparaison.mp4")
    p.add_argument("--width",      type=int,   default=1920)
    p.add_argument("--height",     type=int,   default=1080)
    p.add_argument("--fps",        type=int,   default=30)
    p.add_argument("--max-frames", type=int,   default=0)
    p.add_argument("--title",      default="Classique  vs  Deep Learning")
    p.add_argument("--font-scale", type=float, default=0.7)
    p.add_argument("--transition", type=int,   default=15,
                   help="Durée du fade en/out en frames")
    p.add_argument("--device",     default=None)
    return p.parse_args()


def main():
    args    = parse_args()
    W, H    = args.width, args.height
    FPS_OUT = args.fps
    OUT     = Path(args.output)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Sortie  : {OUT}")
    print(f"  Format  : {W}x{H} @ {FPS_OUT}fps")
    print(f"{'='*60}\n")

    # ── Ouverture des sources ─────────────────────────────────────────────
    composer = FrameComposer(W, H, args.font_scale, args.title)

    # On va composer 4 sources → 3 colonnes × 2 lignes
    # Colonne 1 : farneback (sbs) → left=original, right=farneback HSV
    # Colonne 2 : tracker classique (deepsort annotated) + raft (sbs right)
    # Colonne 3 : baseline 2D (original) + midas (depuis resultat_3d)

    # Taille cible pour chaque panneau vidéo
    cw = [W // 3, W // 3, W - 2 * (W // 3)]
    ph = composer.VID_INNER_H   # hauteur panneau vidéo

    src_farneback = VideoReader(args.farneback, W,        H)       # on crop ensuite
    src_raft      = VideoReader(args.raft,      W,        H)
    src_tracker   = VideoReader(args.tracker,   cw[1],    ph)
    src_vit_midas = VideoReader(args.vit_midas, cw[2],    ph)

    # Nombre de frames = min des sources disponibles
    totals = [s.total_frames for s in [src_farneback, src_raft, src_tracker, src_vit_midas]
              if s.total_frames > 0]
    total_frames = min(totals) if totals else 300
    if args.max_frames:
        total_frames = min(total_frames, args.max_frames)

    print(f"  Frames à composer : {total_frames}\n")

    # Writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT), fourcc, FPS_OUT, (W, H))
    assert writer.isOpened(), f"Impossible de créer {OUT}"

    # ── Boucle de composition ─────────────────────────────────────────────
    print("  Composition en cours...")
    for fi in range(total_frames):
        # Lecture des frames sources
        f_farneback = src_farneback.read()   # side-by-side W×H
        f_raft      = src_raft.read()        # side-by-side W×H
        f_tracker   = src_tracker.read()     # annotated cw[1]×ph
        f_vit_midas = src_vit_midas.read()   # overlay cw[2]×ph

        # ── Découpe des panneaux ──────────────────────────────────────────

        # Colonne 1 : Farneback classique = moitié gauche SBS (original)
        #             RAFT DL              = moitié droite SBS raft
        orig_crop  = split_sbs(f_farneback, "left")   # original
        farn_crop  = split_sbs(f_farneback, "right")  # farneback HSV
        raft_left  = split_sbs(f_raft,      "left")   # original (doublon ok)
        raft_crop  = split_sbs(f_raft,      "right")  # RAFT HSV

        # Redimensionner à la largeur de colonne
        orig_crop = cv2.resize(orig_crop, (cw[0], ph))
        farn_crop = cv2.resize(farn_crop, (cw[0], ph))
        raft_crop = cv2.resize(raft_crop, (cw[0], ph))

        # Colonne 2 : Classique = original (depuis farneback SBS left)
        #             DL        = tracker (DeepSORT annotated)
        col2_classic = cv2.resize(orig_crop,  (cw[1], ph))
        col2_dl      = f_tracker  # déjà à la bonne taille

        # Colonne 3 : Classique = original (sans Z → on dessine un overlay texte)
        #             DL        = vit+midas overlay
        col3_classic = cv2.resize(orig_crop, (cw[2], ph))
        _draw_no_depth_overlay(col3_classic)
        col3_dl = f_vit_midas   # déjà à la bonne taille

        frames_classic = [farn_crop,    col2_classic, col3_classic]
        frames_dl      = [raft_crop,    col2_dl,      col3_dl]

        # ── Métriques live ────────────────────────────────────────────────
        composer.metrics["frame"]             = fi
        composer.metrics["total"]             = total_frames
        composer.metrics["flow_mag_classic"]  = estimate_flow_mag(farn_crop)
        composer.metrics["flow_mag_dl"]       = estimate_flow_mag(raft_crop)
        composer.metrics["depth_mean"]        = estimate_depth_mean(col3_dl)

        # ── Alpha fade ───────────────────────────────────────────────────
        alpha = fade_alpha(fi, total_frames, args.transition)

        # ── Composition ───────────────────────────────────────────────────
        out_frame = composer.compose(frames_classic, frames_dl, fi, total_frames, alpha)

        writer.write(out_frame)

        if (fi + 1) % 50 == 0 or fi == total_frames - 1:
            pct = int(100 * (fi + 1) / total_frames)
            bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
            print(f"  [{bar}] {pct:3d}%  frame {fi+1}/{total_frames}", end="\r")

    print()

    # ── Nettoyage ─────────────────────────────────────────────────────────
    writer.release()
    src_farneback.release()
    src_raft.release()
    src_tracker.release()
    src_vit_midas.release()

    size_mb = OUT.stat().st_size / 1e6
    print(f"\n  ✓ {OUT}  ({size_mb:.1f} MB)\n")


def _draw_no_depth_overlay(frame):
    """Surimprime une grille de coordonnées 2D + texte Z=? pour la colonne classique."""
    h, w = frame.shape[:2]
    # Assombrir légèrement
    frame[:] = (frame.astype(np.float32) * 0.6).astype(np.uint8)
    # Grille 2D
    for gx in range(0, w, w // 5):
        cv2.line(frame, (gx, 0), (gx, h), (40, 40, 60), 1)
    for gy in range(0, h, h // 4):
        cv2.line(frame, (0, gy), (w, gy), (40, 40, 60), 1)
    # Axes X Y
    cv2.arrowedLine(frame, (20, h - 30), (100, h - 30), (100, 100, 200), 2, tipLength=0.3)
    cv2.arrowedLine(frame, (20, h - 30), (20,  h - 110), (100, 100, 200), 2, tipLength=0.3)
    put(frame, "X", (105, h - 26), scale=0.55, color=(100, 100, 200))
    put(frame, "Y", (10,  h - 115), scale=0.55, color=(100, 100, 200))
    # Z absent
    put_centered(frame, "Z = ?", w // 2, h // 2,
                 scale=1.1, color=(60, 60, 180), thickness=2, bold=True)
    put_centered(frame, "profondeur inconnue", w // 2, h // 2 + 35,
                 scale=0.55, color=(80, 80, 140))


if __name__ == "__main__":
    main()
