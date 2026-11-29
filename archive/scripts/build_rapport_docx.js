const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  HeadingLevel, AlignmentType, BorderStyle, WidthType, ShadingType,
  PageBreak, TabStopType, LevelFormat, Header, Footer
} = require("docx");
const fs = require("fs");

const BLUE    = "1E3A5F";
const MIDBLUE = "2E6DA4";
const GRAY    = "F5F7FA";
const DGRAY   = "444444";
const WHITE   = "FFFFFF";
const GREEN   = "1A5C35";
const ORANGE  = "8B4000";
const RED_C   = "7B1D1D";
const PURPLE  = "4A235A";

const brd = (c="CCCCCC") => ({
  top:{style:BorderStyle.SINGLE,size:1,color:c},
  bottom:{style:BorderStyle.SINGLE,size:1,color:c},
  left:{style:BorderStyle.SINGLE,size:1,color:c},
  right:{style:BorderStyle.SINGLE,size:1,color:c}
});
const cm = {top:100,bottom:100,left:150,right:150};

function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    spacing:{before:400,after:200},
    border:{bottom:{style:BorderStyle.SINGLE,size:8,color:MIDBLUE,space:6}},
    children:[new TextRun({text,font:"Arial",size:36,bold:true,color:BLUE})]
  });
}
function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    spacing:{before:280,after:140},
    children:[new TextRun({text,font:"Arial",size:28,bold:true,color:MIDBLUE})]
  });
}
function h3(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_3,
    spacing:{before:200,after:100},
    children:[new TextRun({text,font:"Arial",size:24,bold:true,color:DGRAY})]
  });
}
function p(text, opts={}) {
  return new Paragraph({
    spacing:{after:140},
    alignment: opts.center ? AlignmentType.CENTER : AlignmentType.JUSTIFIED,
    children:[new TextRun({
      text, font:"Arial", size:22,
      color:opts.color||"222222",
      bold:opts.bold||false,
      italics:opts.italic||false
    })]
  });
}
function bul(text) {
  return new Paragraph({
    numbering:{reference:"bullets",level:0},
    spacing:{after:80},
    children:[new TextRun({text,font:"Arial",size:22,color:"222222"})]
  });
}
function sp(n=1) {
  return Array.from({length:n},()=>new Paragraph({spacing:{after:80},children:[]}));
}
function pb() {
  return new Paragraph({children:[new PageBreak()]});
}
function callout(text, color=GREEN, bg="EAF5F0") {
  return new Paragraph({
    spacing:{after:160,before:160},
    border:{
      left:{style:BorderStyle.THICK,size:16,color,space:8},
      top:{style:BorderStyle.NONE},
      right:{style:BorderStyle.NONE},
      bottom:{style:BorderStyle.NONE}
    },
    shading:{fill:bg,type:ShadingType.CLEAR},
    children:[new TextRun({text,font:"Arial",size:22,color:"222222",italics:true})]
  });
}
function makeTable(headers, rows, colWidths) {
  const tWidth = colWidths.reduce((a,b)=>a+b,0);
  return new Table({
    width:{size:tWidth,type:WidthType.DXA},
    columnWidths:colWidths,
    rows:[
      new TableRow({
        tableHeader:true,
        children:headers.map((h,i)=>new TableCell({
          borders:brd(MIDBLUE),
          shading:{fill:BLUE,type:ShadingType.CLEAR},
          margins:cm,
          width:{size:colWidths[i],type:WidthType.DXA},
          children:[new Paragraph({
            children:[new TextRun({text:h,bold:true,color:WHITE,font:"Arial",size:20})]
          })]
        }))
      }),
      ...rows.map((row,ri)=>new TableRow({
        children:row.map((cell,ci)=>new TableCell({
          borders:brd("CCCCCC"),
          shading:{fill:ri%2===0?WHITE:GRAY,type:ShadingType.CLEAR},
          margins:cm,
          width:{size:colWidths[ci],type:WidthType.DXA},
          children:[new Paragraph({
            children:[new TextRun({text:cell,font:"Arial",size:20,color:"222222"})]
          })]
        }))
      }))
    ]
  });
}
function codeBlock(text) {
  return new Paragraph({
    spacing:{after:160,before:160},
    shading:{fill:"1E1E2E",type:ShadingType.CLEAR},
    border:brd("444444"),
    children:[new TextRun({text,font:"Courier New",size:18,color:"A8D8A8"})]
  });
}
function errorBlock(text) {
  return new Paragraph({
    spacing:{after:120,before:120},
    shading:{fill:"FFF0F0",type:ShadingType.CLEAR},
    border:{left:{style:BorderStyle.THICK,size:16,color:"CC0000",space:8},
            top:{style:BorderStyle.NONE},right:{style:BorderStyle.NONE},bottom:{style:BorderStyle.NONE}},
    children:[new TextRun({text,font:"Courier New",size:18,color:"880000"})]
  });
}

// ════════════════════════════════════════════════════════════════════════════
const children = [

// ── PAGE DE TITRE ────────────────────────────────────────────────────────
new Paragraph({spacing:{before:1440,after:120},alignment:AlignmentType.CENTER,
  children:[new TextRun({text:"RAPPORT DE PROJET",font:"Arial",size:64,bold:true,color:BLUE})]}),
new Paragraph({spacing:{after:80},alignment:AlignmentType.CENTER,
  children:[new TextRun({text:"Analyse de Mouvement Vidéo",font:"Arial",size:40,color:MIDBLUE})]}),
new Paragraph({spacing:{after:80},alignment:AlignmentType.CENTER,
  children:[new TextRun({text:"De l'Optical Flow Classique au Deep Learning",font:"Arial",size:32,color:MIDBLUE,italics:true})]}),
...sp(3),
new Paragraph({spacing:{after:80},alignment:AlignmentType.CENTER,
  children:[new TextRun({text:"Auteur : Amine Terbouche",font:"Arial",size:24,color:DGRAY})]}),
new Paragraph({spacing:{after:80},alignment:AlignmentType.CENTER,
  children:[new TextRun({text:"Environnement : Windows · Python 3.12 · OpenCV · PyTorch · NVIDIA RTX 2050",font:"Arial",size:22,color:DGRAY})]}),
new Paragraph({spacing:{after:80},alignment:AlignmentType.CENTER,
  children:[new TextRun({text:"Mai 2026",font:"Arial",size:22,color:DGRAY})]}),
pb(),

// ── RÉSUMÉ EXÉCUTIF ──────────────────────────────────────────────────────
h1("Résumé exécutif"),
p("Ce rapport documente un projet de recherche appliquée sur l'analyse automatique du mouvement dans des vidéos, conduit de façon progressive et itérative au travers de deux notebooks Python complémentaires. Le premier notebook (optical_flow_version_plus.ipynb) pose les fondations avec les méthodes classiques de vision par ordinateur. Le second (test_stride.ipynb) franchit le cap du deep learning en intégrant RAFT pour le flux optique, un tracker sémantique basé sur ViT, MiDaS pour la profondeur monoculaire, et DeepSORT pour le tracking multi-objets."),
p("La trajectoire technique reflète une montée en abstraction progressive : des pixels bruts aux vecteurs de flux, des vecteurs à une trajectoire pseudo-3D, et des trajectoires à une compréhension plus riche du mouvement incluant la profondeur et la sémantique. Chaque transition a été motivée par une limitation concrète identifiée dans la phase précédente."),
p("Sur le plan technique, le projet a dû résoudre de nombreux problèmes d'environnement Windows (Python 3.14 incompatible avec PyTorch, CUDA non détecté, liens de téléchargement expirés, conflits de version) avant de se concentrer sur les aspects algorithmiques. Ces difficultés sont documentées en détail car elles constituent elles-mêmes une part importante de l'expérience acquise."),
...sp(1),

// ── SECTION 1 ────────────────────────────────────────────────────────────
h1("1. Contexte et point de départ"),
h2("1.1 Cahier des charges initial"),
p("Le projet démarre à partir d'un notebook basique d'optical flow utilisant OpenCV et la méthode de Farneback pour analyser le mouvement dans une vidéo de biceps curls (exemple2.mp4). Ce point de départ fournissait une base fonctionnelle mais très limitée : le flux optique était calculé sur toute la frame sans distinction de zone, le signal de mouvement était brut et bruité, et il n'existait aucun mécanisme de sélection de la zone d'intérêt."),
p("Le cahier des charges initial portait sur trois axes : permettre à l'utilisateur de sélectionner interactivement une région d'intérêt (ROI) sur la vidéo, suivre cette région avec un tracker robuste, et calculer le signal de mouvement uniquement dans cette zone pour en extraire des métriques exploitables (répétitions, cadence, fatigue)."),
callout("Point de départ : un calcul de flux dense sur toute la frame, sans ROI, sans tracker, sans analyse temporelle du signal produit. Les deux notebooks constituent la réponse progressive à cette limitation.", GREEN, "EAF5F0"),
...sp(1),

h2("1.2 Vue d'ensemble des deux notebooks"),
makeTable(
  ["Notebook","Fichier","Approche","Technologies principales"],
  [
    ["NB 1","optical_flow_version_plus.ipynb","Méthodes classiques","OpenCV, Farneback, Lucas-Kanade, MOG2"],
    ["NB 2","test_stride.ipynb","Deep learning","RAFT, ViT, MiDaS, DeepSORT, YOLOv8"],
  ],
  [600,2800,2400,2600]
),
...sp(1),
pb(),

// ── SECTION 2 ─────────────────────────────────────────────────────────────
h1("2. Notebook 1 — Pipeline classique (optical_flow_version_plus.ipynb)"),
h2("2.1 Architecture en deux passes"),
p("La structure du notebook repose sur un principe fondamental : deux parcours distincts de la vidéo. La première passe (cellule 5) parcourt toute la vidéo pour collecter le signal de mouvement dans la ROI trackée et calculer toutes les métriques globales (nombre de répétitions, cadence, durée par rep). La deuxième passe (cellule 7) rejoue la vidéo en temps réel pour générer la vidéo annotée, en exploitant les métriques déjà calculées pour les afficher en incrustation."),
p("Ce choix délibéré d'architecture en deux passes présente un avantage clé : lors du rendu vidéo, toutes les informations (nombre total de reps, position dans le signal) sont déjà connues. L'inconvénient est le double parcours de la vidéo, acceptable pour des séquences courtes analysées hors ligne."),
...sp(1),

h2("2.2 Cellule 1 — Configuration globale et fail early"),
p("Tous les hyperparamètres sont centralisés dans la cellule d'import : VIDEO_PATH, OUTPUT_PATH, FRAME_W/H (640x360), TRACKER_TYPE (CSRT ou KCF). Le principe du « fail early » est appliqué dès le départ avec un assert sur l'existence du fichier vidéo, évitant des erreurs tardives dans la boucle principale."),
codeBlock("assert Path(VIDEO_PATH).exists(), f\"Vidéo introuvable : {VIDEO_PATH}\""),
...sp(1),

h2("2.3 Cellule 2 — Chargement vidéo et reset du curseur"),
p("La première frame est extraite et conservée pour deux usages : l'affichage dans le notebook via matplotlib, et la sélection de ROI en cellule 3. Une subtilité importante est documentée dans le code : après lecture de la première frame via cap.read(), le curseur vidéo est à la position 1. L'appel cap.set(CAP_PROP_POS_FRAMES, 0) le remet à zéro pour que la boucle principale reparte du début. Sans ce reset, la première frame serait sautée dans l'analyse."),
...sp(1),

h2("2.4 Cellule 3 — Sélection interactive de la ROI"),
p("cv2.selectROI ouvre une fenêtre native OpenCV (hors du notebook) où l'utilisateur dessine un rectangle par clic-glisser. ESPACE ou ENTRÉE pour valider, C pour annuler. La vérification visuelle est ensuite affichée dans matplotlib avec le rectangle vert superposé à la frame originale. Un assert sur w > 0 and h > 0 protège contre une sélection vide."),
...sp(1),

h2("2.5 Cellule 4 — Factory du tracker"),
p("La fonction make_tracker() encapsule la création du tracker KCF ou CSRT dans un dictionnaire de factories. Cette encapsulation est cruciale : un tracker OpenCV ne peut pas être réinitialisé une fois créé. Lors du rendu vidéo en cellule 7, il faut instancier un nouveau tracker propre depuis le début — la factory permet de le faire en une ligne sans dupliquer la logique."),
p("CSRT (Channel and Spatial Reliability Tracking) est recommandé pour les membres du corps car il est robuste aux déformations de forme — un bras qui se plie change d'aspect à chaque frame. KCF (Kernelized Correlation Filters) est plus rapide mais moins fiable sur les objets qui se déforment."),
callout("Leçon apprise : un tracker OpenCV est un objet à usage unique. La factory make_tracker() permet de le recréer proprement pour chaque passe de la vidéo, sans duplication de code.", GREEN, "EAF5F0"),
...sp(1),

h2("2.6 Cellule 5 — Première passe : Farneback et collecte du signal"),
p("C'est le cœur du notebook. La boucle lit chaque frame, met à jour le tracker CSRT, calcule le flux optique dense de Farneback sur toute la frame, extrait la sous-matrice du flux dans la ROI trackée courante, convertit les composantes (dx, dy) en magnitude via cv2.cartToPolar, et accumule la magnitude moyenne dans signal_raw."),
p("Les paramètres de Farneback ont été choisis empiriquement : pyr_scale=0.5 (pyramide à 3 niveaux), winsize=15 (fenêtre de lissage polynomial), iterations=3 (passes de raffinement), poly_n=5, poly_sigma=1.2. La sécurisation des bornes (max(0, rx), min(FRAME_W, rx+rw)) protège contre les rares cas où le tracker prédit une position partiellement hors de la frame."),
p("Un export CSV (frames_output.csv) est proposé en fin de cellule via pandas pour une analyse externe du signal brut."),
...sp(1),

h2("2.7 Cellule 6 — Lissage, métriques et détection des répétitions"),
p("Le lissage Savitzky-Golay (window_length=11, polyorder=2) est préféré à la moyenne mobile classique car il préserve mieux les pics : une moyenne mobile arrondit et retarde les extrema, ce qui biaiserait la détection des répétitions. Savitzky-Golay ajuste un polynôme local sur une fenêtre glissante et conserve les maxima."),
p("Le seuil de détection est calculé dynamiquement : mean + 0.5 * std. Ce seuil adaptatif s'ajuste automatiquement à l'amplitude du signal, quelle que soit la vidéo analysée. Le paramètre distance=10 impose une séparation minimale de 10 frames entre deux pics, évitant de compter deux fois le même mouvement sur un signal légèrement bruité."),
p("Le deuxième graphe (durée par répétition en barres) révèle la fatigue : une tendance haussière dans les durées indique que les répétitions prennent de plus en plus de temps. Les barres dépassant moyenne × 1.2 sont colorées en rouge comme signal d'alerte biomécanique."),
makeTable(
  ["Métrique","Formule","Interprétation"],
  [
    ["Nombre de reps","len(peaks)","Pics détectés dans le signal lissé"],
    ["Cadence","nb_reps / (durée_s / 60)","Reps par minute"],
    ["Durée moyenne/rep","mean(diff(peaks)) / FPS","Temps moyen entre deux pics (secondes)"],
    ["Signal fatigue","durée_rep > moyenne × 1.2","Ralentissement progressif détecté"],
  ],
  [2000,2800,3000]
),
...sp(1),

h2("2.8 Cellule 7 — Deuxième passe : rendu vidéo annoté"),
p("La deuxième passe rejoue la vidéo depuis le début avec un nouveau tracker réinitialisé. La fonction signal_to_img() génère à chaque frame une image BGR du graphe matplotlib courant, affichant le signal déjà calculé avec une ligne jaune verticale indiquant la position temporelle courante. Ce graphe en incrustation (320x160 px) est superposé en bas à droite de la frame."),
p("La ligne jaune verticale est une contribution importante de cette cellule : sans elle, le graphe serait statique et peu informatif. Avec elle, le spectateur comprend immédiatement sa position dans la séquence de mouvement. Les vecteurs de flux sont dessinés dans la ROI avec un pas de 12 pixels pour ne pas surcharger visuellement la frame."),
...sp(1),

h2("2.9 Cellule 8 — Lucas-Kanade sparse : un signal plus propre"),
p("La motivation du passage de Farneback dense à Lucas-Kanade sparse est la qualité du signal. Farneback calcule le flux sur tous les pixels de la ROI, y compris les zones uniformes (fond, zones sans texture) qui produisent un flux nul mais parasitent la moyenne. Lucas-Kanade ne travaille que sur les points Shi-Tomasi, c'est-à-dire ceux qui présentent un fort gradient dans les deux directions."),
p("Les paramètres Shi-Tomasi utilisés : maxCorners=100, qualityLevel=0.01, minDistance=7, blockSize=7. Les paramètres Lucas-Kanade : winSize=(15,15), maxLevel=2, criteria=EPS|COUNT avec seuils 0.03 px et 20 itérations. Le paramètre REDETECT_EVERY=15 est crucial : sans re-détection périodique, les points Shi-Tomasi dérivent progressivement hors de la ROI au fil des frames. Toutes les 15 frames, de nouveaux points sont détectés dans la ROI courante."),
p("La cellule stocke séparément signal_dx et signal_dy (composantes horizontale et verticale du déplacement moyen), matière première des analyses directionnelles de la cellule 9."),
...sp(1),

h2("2.10 Cellule 9 — Flux directionnel et phases du mouvement"),
p("La séparation dy < 0 (montée) / dy > 0 (descente) exploite la convention de coordonnées OpenCV : y=0 est en haut de l'image. Un mouvement vers le haut (curl biceps phase concentrique) produit dy négatif. Cette convention contre-intuitive est documentée dans un commentaire prominent."),
p("La cellule segmente automatiquement les phases : phase = 1 (montée) si dy_smooth < 0, phase = -1 (descente) sinon. Les transitions entre phases (np.diff(phase) != 0) donnent la durée de chaque phase concentrique et excentrique en secondes. Le graphe dx révèle les compensations latérales : pour un curl biceps, dx devrait rester proche de zéro. S'il oscille, cela trahit une rotation du tronc ou un balancement du bras."),
...sp(1),

h2("2.11 Cellule 10 — Visualisation HSV du flux"),
p("La représentation HSV encode la direction du flux dans la teinte (Hue) et son intensité dans la luminosité (Value). Hue varie de 0° (rouge = flux vers la droite) à 120° (vert = flux vers le bas) à 240° (bleu = flux vers la gauche). Un pixel noir signifie que la zone est immobile. La saturation est fixée à 255 (couleur pure). La vidéo générée (resultat_couleurs.mp4) est en format side-by-side : frame originale à gauche, visualisation HSV à droite."),
...sp(1),

h2("2.12 Cellule 11 — Heatmap accumulée"),
p("La heatmap est construite en accumulant pixel par pixel la magnitude du flux optique sur toutes les frames. La division par n_frames (nombre total de frames) produit une magnitude moyenne par pixel, rendant la heatmap comparable entre vidéos de durées différentes. cv2.applyColorMap avec COLORMAP_JET encode les valeurs de bleu (zone immobile) à rouge (zone très active)."),
p("La superposition de la heatmap sur la première frame (alpha blending : 40% frame + 60% heatmap) permet de localiser visuellement les zones d'activité sur le sujet. La heatmap révèle les compensations involontaires : une zone chaude inattendue (une épaule, le fond) indique soit une mauvaise exécution soit un bruit de fond."),
...sp(1),

h2("2.13 Cellule 12 — Multi-ROI et corrélation croisée"),
p("La sélection de N ROIs (N_ROIS=2 par défaut) indépendantes permet de comparer le mouvement entre plusieurs zones anatomiques — typiquement le bras gauche et le bras droit. Chaque ROI produit son propre signal de mouvement, lissé par Savitzky-Golay. La corrélation croisée via np.correlate(mode='full') mesure l'accord entre deux signaux à tous les décalages temporels possibles. La différence instantanée (signal_0 - signal_1) détecte directement les asymétries : si une couleur domine, un côté travaille plus que l'autre."),
...sp(1),

h2("2.14 Cellule 13 — Background Subtraction et trajectoire du centroïde"),
p("MOG2 (Mixture of Gaussians v2) modélise le fond en apprenant la distribution statistique de chaque pixel sur les premières frames (history=100, varThreshold=50). detectShadows=False évite que les ombres soient comptées comme foreground. Un nettoyage morphologique (MORPH_OPEN avec un noyau elliptique 5×5) supprime les petits bruits isolés dans le masque binaire."),
p("Le centroïde du masque foreground est calculé via cv2.moments (m10/m00, m01/m00). Contrairement au tracker qui suit une ROI manuelle, le centroïde reflète le centre de masse de tout le mouvement visible dans la frame — il ne nécessite aucune sélection préalable. La trajectoire est tracée avec un dégradé de couleur plasma (violet au début → jaune à la fin) pour encoder le temps."),
...sp(1),

h2("2.15 Cellule 14 — Dashboard final"),
p("Le dashboard agrège tous les résultats dans une grille GridSpec 3×4 avec 7 graphes : signal Farneback vs Lucas-Kanade superposés, phases concentrique/excentrique (dy), durée par répétition avec alertes fatigue, heatmap accumulée, trajectoire du centroïde BGS, corrélation croisée multi-ROI, et visualisation de la magnitude du flux. Les graphes multi-ROI sont optionnels et affichent un message placeholder si la cellule 12 n'a pas été exécutée."),
...sp(1),
pb(),

// ── SECTION 3 ─────────────────────────────────────────────────────────────
h1("3. Notebook 2 — Deep learning (test_stride.ipynb)"),
h2("3.1 Motivations du passage au deep learning"),
p("Après la construction de la pipeline classique, trois limitations fondamentales sont clairement identifiées. Premièrement, Farneback fait des hypothèses de régularité locale qui ne tiennent pas sur les bords des objets en mouvement ou lors d'occultations. Deuxièmement, le tracker CSRT/KCF suit des pixels sans comprendre ce qu'il suit — si l'objet change d'apparence ou sort du champ, le tracker est perdu. Troisièmement, toutes les métriques restent en pixels sans aucune information de profondeur."),
p("Ces trois limitations ont une réponse dans le deep learning : RAFT pour un flux optique de meilleure qualité, ViT pour un tracking sémantique basé sur des représentations apprises, et MiDaS pour estimer la profondeur depuis une seule caméra."),
callout("Changement de philosophie : on passe de l'ingénierie de features (Farneback, Shi-Tomasi, MOG2) à l'exploitation de représentations apprises sur des millions d'images. Les modèles pré-entraînés encapsulent des années d'entraînement — on en bénéficie sans ré-entraînement.", PURPLE, "F5EEF8"),
...sp(1),

h2("3.2 Cellule 1 — Configuration et vérification de l'environnement"),
p("La cellule d'import est plus complexe que dans le premier notebook car elle intègre PyTorch, les transformers Hugging Face, RAFT (dont le répertoire core/ doit être ajouté à sys.path manuellement), et DeepSORT. Les vérifications affichent le device (CUDA ou CPU), la version de PyTorch, et la version d'OpenCV. DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu') adapte automatiquement l'exécution au matériel disponible."),
...sp(1),

h2("3.3 Cellule 2 — Extraction de toutes les frames en mémoire"),
p("Contrairement au premier notebook qui lit la vidéo à la volée frame par frame, ce notebook extrait toutes les frames en mémoire au départ (MAX_FRAMES=300 par défaut). Trois représentations sont maintenues en parallèle : frames_bgr (liste de tableaux NumPy BGR uint8, pour OpenCV), frames_rgb (liste float32 normalisée [0,1], pour les modèles deep learning), et frames_tensor (tenseur PyTorch de shape N×C×H×W, format standard pour tous les modèles)."),
p("Ce choix de tout charger en mémoire simplifie le code des cellules suivantes (pas de gestion de flux vidéo) au prix d'une consommation RAM plus élevée (~300 frames × 640×360×3 ≈ 200 MB)."),
...sp(1),

h2("3.4 Cellule 3 — Le stride adaptatif automatique"),
p("Le stride adaptatif est la contribution transversale originale de ce notebook. L'idée centrale : sur des vidéos à mouvement lent, le changement entre deux frames consécutives est si faible que RAFT produirait du bruit. Sur des vidéos rapides, traiter toutes les frames est coûteux mais nécessaire."),
p("La solution en deux étapes : d'abord, mesurer la diff L1 médiane entre toutes les paires de frames consécutives (différence absolue moyenne des niveaux de gris, calculée en quelques ms). Ensuite, choisir le stride tel que le changement entre frame[i] et frame[i+stride] atteigne un seuil cible TARGET_DIFF=3.0 niveaux de gris."),
codeBlock("diff_per_frame = float(np.median(diffs))\nAUTO_STRIDE = max(1, min(8, round(TARGET_DIFF / diff_per_frame)))"),
p("Le clamping à [1, 8] protège contre deux cas extrêmes : stride=0 (impossible) et stride>8 (RAFT devient peu fiable car les déplacements inter-frames sont trop grands pour ses hypothèses). Un graphe de vérification affiche la distribution des diffs et la diff réelle entre frames espacées de AUTO_STRIDE pour confirmer que le stride choisi est cohérent."),
callout("Règle d'or du stride : AUTO_STRIDE s'applique uniquement au calcul RAFT et à Farneback. Les trackers (CSRT, DeepSORT) et le modèle MiDaS travaillent toujours sur frame[i+1] pour conserver la continuité du tracking.", GREEN, "EAF5F0"),
...sp(1),

h2("3.5 Cellule 5 — RAFT : flux optique par réseau de neurones"),
p("RAFT (Recurrent All-Pairs Field Transforms, Teed & Deng 2020) représente une rupture avec l'approche de Farneback. Farneback fait des hypothèses locales (le flux varie lentement dans l'espace, il peut être approché par un polynôme). RAFT n'a pas de telles hypothèses — il apprend les correspondances entre pixels depuis des données d'entraînement."),
p("Le mécanisme central est le volume de corrélation 4D : pour chaque pixel de la frame 1, on calcule sa similarité avec chaque pixel de la frame 2. Un réseau GRU (recurrent) affine ensuite itérativement l'estimation du flux en consultant ce volume — 20 itérations donnent un résultat de haute qualité, 12 itérations donnent 85% de la qualité en 40% du temps."),
p("L'InputPadder est indispensable : RAFT requiert des dimensions d'image divisibles par 8 (contrainte de l'architecture pyramidale). Le padder ajoute des pixels noirs si nécessaire et rogne le résultat. Les poids utilisés sont raft-sintel.pth, entraîné sur le dataset Sintel — bien généralisable aux vidéos réelles de mouvement humain."),
p("La cellule calcule le flux sur toutes les paires de frames espacées de AUTO_STRIDE, stocke les champs de flux dans flows_raft et accumule la magnitude moyenne dans signal_raft. Une cellule annexe génère une vidéo side-by-side (raft_side_by_side.mp4) avec la frame originale à gauche et la visualisation HSV du flux RAFT à droite."),
...sp(1),

h2("3.6 Cellule 7 — Comparaison RAFT vs Farneback"),
p("Cette cellule recalcule le flux Farneback sur exactement les mêmes paires de frames (avec le même stride) pour une comparaison équitable. La visualisation côte à côte sur la frame centrale montre visuellement les différences : RAFT produit des contours de flux plus nets aux bords des objets et lors des occultations partielles, là où Farneback génère un flux flou et peu précis."),
p("La comparaison des signaux temporels est normalisée entre [0, 1] pour rendre les amplitudes comparables (les deux méthodes n'ont pas la même unité de magnitude). La corrélation entre les deux signaux est typiquement supérieure à 0.85 : les deux méthodes détectent les mêmes moments de mouvement intense, mais RAFT est qualitativement plus précis spatialement."),
...sp(1),

h2("3.7 Cellule 8 — Tracker sémantique ViT"),
p("Le tracker ViT introduit une approche radicalement différente : au lieu de suivre des pixels, on suit une signature sémantique. Le modèle ViT-Base/16 pré-entraîné sur ImageNet-21k (google/vit-base-patch16-224, ~330 MB) découpe chaque frame en patches de 16×16 pixels et produit via self-attention un vecteur de 768 dimensions par patch (196 patches pour une image 224×224)."),
p("Pour le tracking, on identifie les patches qui chevauchent la ROI sélectionnée par l'utilisateur, on calcule leur feature moyenne comme référence, et à chaque nouvelle frame on cherche la fenêtre de patches dont les features sont les plus similaires (similarité cosinus). La résolution est limitée à 16px (taille d'un patch), mais le tracking est robuste aux changements d'éclairage et de texture que le tracker pixel ne gère pas."),
p("Le mapping patches → coordonnées image est calculé analytiquement : ViT redimensionne à 224×224 avant de découper en patches 16×16, produisant une grille 14×14. La position de chaque patch dans l'espace de la frame originale (640×360) est calculée via PATCH_W = FRAME_W / 14 et PATCH_H = FRAME_H / 14."),
...sp(1),

h2("3.8 Cellule 10 — MiDaS : profondeur monoculaire"),
p("MiDaS (Mixed Dataset Depth Estimation) est un réseau pré-entraîné sur un mélange de datasets de profondeur (ReDWeb, DIML, Movies, MegaDepth, WSVD, IRS, HR-WSI). Cette diversité d'entraînement lui confère une bonne généralisation sur des vidéos réelles. La variante DPT_Hybrid chargée via torch.hub est un compromis entre la précision de DPT_Large et la vitesse de MiDaS_small."),
p("La carte de profondeur retournée est relative : les valeurs indiquent des profondeurs relatives entre pixels de la même frame, mais ne sont pas comparables entre frames différentes et ne sont pas en mètres réels. Une valeur haute signifie proche de la caméra (avant-plan), une valeur basse signifie loin. La carte est interpolée via torch.nn.functional.interpolate pour retrouver la résolution de travail (640×360)."),
p("La profondeur est ensuite extraite dans la ROI à chaque frame (depth_in_roi : profondeur moyenne dans la zone trackée) pour construire l'axe Z de la trajectoire pseudo-3D."),
...sp(1),

h2("3.9 Cellule 11 — Reconstruction pseudo-3D"),
p("La trajectoire pseudo-3D combine trois sources d'information : les positions x,y fournies par le tracker ViT (centre de la fenêtre de patches la plus similaire), et la profondeur z fournie par MiDaS dans la ROI trackée. RAFT n'est pas directement utilisé ici pour les x,y — c'est le tracker ViT qui fournit la position absolue, RAFT fournit la magnitude du mouvement pour le signal."),
p("Une trajectoire alternative (cellule 15) utilise RAFT pour les x,y en accumulant les déplacements moyens dans la ROI : dx_mean et dy_mean sont accumulés frame par frame pour obtenir une position absolue. Cette approche est plus précise pour les petits mouvements mais accumule une dérive sur les longues séquences. Un lissage Savitzky-Golay (window=11, polyorder=2) est appliqué aux trois composantes avant visualisation."),
p("La visualisation matplotlib 3D utilise un dégradé plasma (violet→jaune) pour encoder le temps, avec des marqueurs distincts pour le point de départ (vert) et d'arrivée (rouge). La cellule 12 génère également une version interactive en Plotly avec rotation, zoom et hover affichant les coordonnées (t, x, z) au survol."),
...sp(1),

h2("3.10 Cellule 13 — DeepSORT : tracking multi-objets"),
p("DeepSORT (Simple Online Realtime Tracking with a Deep Association Metric) combine deux mécanismes complémentaires : le filtre de Kalman prédit la position future de chaque objet basée sur sa vitesse observée, et un réseau ReID (réidentification) associe une signature d'apparence à chaque objet. Cette combinaison maintient l'identité d'un objet même lors d'occultations temporaires."),
p("YOLOv8n (nano, ~6 MB, téléchargement automatique) est utilisé comme détecteur avec un seuil de confiance de 0.3. DeepSORT avec n_init=3 exige 3 détections consécutives avant de confirmer un track, filtrant les faux positifs. max_age=30 supprime un track après 30 frames sans détection correspondante."),
p("La palette de couleurs par objet est générée via np.random.seed(abs(hash(str(track_id))) % (2**31)), corrigeant le problème de certaines versions de deep-sort-realtime qui retournent le track_id en string plutôt qu'en entier. Les trajectoires de chaque objet tracké sont stockées dans track_histories pour la visualisation et dans all_tracks pour la fusion de features en cellule 14."),
...sp(1),

h2("3.11 Cellule 14 — Fusion RAFT + ViT + MiDaS + DeepSORT"),
p("La cellule de fusion est l'aboutissement du notebook : pour chaque objet détecté par DeepSORT, on construit un vecteur de features complet combinant les quatre sources. Pour chaque frame où l'objet est visible, on extrait la magnitude RAFT dans la bounding box de l'objet (flows_raft indexé par AUTO_STRIDE), la profondeur MiDaS moyenne dans cette même bounding box, et la similarité ViT locale."),
p("Le résultat est un dictionnaire fused_tracks contenant pour chaque objet tracké ses frames de présence, son historique de profondeur (depth z), sa magnitude RAFT (intensité du mouvement), et son signal de changement ViT. Cette représentation multi-modale est visualisée par un graphe à trois sous-figures par objet."),
...sp(1),
pb(),

// ── SECTION 4 ─────────────────────────────────────────────────────────────
h1("4. Problèmes d'environnement résolus"),
h2("4.1 Python 3.14 incompatible avec PyTorch"),
errorBlock("PyTorch : 2.11.0+cpu\nCUDA dispo : False"),
p("Python 3.14 (version du Microsoft Store) est trop récente pour PyTorch qui ne supporte pas encore cette version. Toutes les tentatives d'installation de PyTorch CUDA échouaient silencieusement avec un fallback sur la version CPU. Solution : basculer le kernel Jupyter vers Python 3.12 en l'enregistrant via ipykernel."),
...sp(1),

h2("4.2 torchaudio crée des conflits"),
errorBlock("ERROR: Could not find a version that satisfies the requirement torchaudio"),
p("torchaudio n'est pas nécessaire pour ce projet mais il était inclus dans certaines commandes d'installation copiées depuis la documentation PyTorch. Sa présence crée des conflits de version avec torch+cu118. Solution : le retirer de toutes les commandes pip install."),
...sp(1),

h2("4.3 git absent sur Windows"),
errorBlock("'git' n'est pas reconnu en tant que commande interne ou externe"),
p("Le script d'installation de RAFT utilisait git clone. Solution : télécharger le ZIP directement via urllib.request.urlretrieve depuis l'URL GitHub et extraire avec zipfile. Cela évite toute dépendance à git."),
codeBlock("url = \"https://github.com/princeton-vl/RAFT/archive/refs/heads/master.zip\"\nurllib.request.urlretrieve(url, \"RAFT_master.zip\")\nwith zipfile.ZipFile(\"RAFT_master.zip\", \"r\") as z:\n    z.extractall(\".\")"),
...sp(1),

h2("4.4 Poids RAFT introuvables"),
errorBlock("Failed to retrieve file url: Cannot retrieve the public link of the file.\nHTTPError: HTTP Error 401: Unauthorized\nHTTPError: HTTP Error 404: Not Found"),
p("Trois liens successifs ont échoué : le Google Drive officiel avait changé ses permissions, HuggingFace nécessitait une authentification, et le lien GitHub Releases n'existait plus. Solution finale : téléchargement manuel depuis le Google Drive des auteurs et placement du fichier raft-sintel.pth dans RAFT/models/."),
...sp(1),

h2("4.5 track_id DeepSORT retourné en string"),
errorBlock("TypeError: Cannot cast scalar from dtype('<U37') to dtype('int64')"),
p("Certaines versions de deep-sort-realtime retournent le track_id comme string ('1', '2') au lieu d'un entier. np.random.seed() n'accepte que des entiers. Solution : abs(hash(str(track_id))) % (2**31) convertit n'importe quelle représentation en entier valide."),
...sp(1),

h2("4.6 Plotly nécessite nbformat"),
errorBlock("ValueError: Mime type rendering requires nbformat>=4.2.0 but it is not installed"),
p("Plotly dans Jupyter nécessite nbformat pour le rendu inline. Solution : pip install nbformat --upgrade puis pio.renderers.default = 'iframe'. Le renderer iframe génère un iframe HTML dans la cellule, compatible avec tous les environnements Jupyter locaux sur Windows."),
...sp(1),
pb(),

// ── SECTION 5 ─────────────────────────────────────────────────────────────
h1("5. Bilan technique"),
h2("5.1 Comparaison des approches de flux optique"),
makeTable(
  ["Méthode","Notebook","Précision spatiale","Vitesse","Occultations"],
  [
    ["Farneback dense","NB 1 + NB 2","Moyenne (hypothèses locales)","Temps réel","Faible"],
    ["Lucas-Kanade sparse","NB 1","Bonne (points texturés)","Temps réel","Faible"],
    ["RAFT (iters=20)","NB 2","Très bonne (appris)","~0.05 s/frame (GPU)","Bonne"],
    ["RAFT (iters=12)","NB 2","Bonne","~0.03 s/frame (GPU)","Bonne"],
  ],
  [2200,1200,2200,1800,1600]
),
...sp(1),

h2("5.2 Comparaison des approches de tracking"),
makeTable(
  ["Méthode","Notebook","Type","Occultations","Sélection"],
  [
    ["KCF","NB 1","Corrélation fréquentielle","Faible","Manuelle ROI"],
    ["CSRT","NB 1","Spatiale contrainte","Moyenne","Manuelle ROI"],
    ["ViT patches","NB 2","Sémantique (Transformer)","Bonne","Manuelle ROI"],
    ["DeepSORT + YOLO","NB 2","Pixel + ReID","Bonne","Automatique"],
  ],
  [1600,1000,2200,1800,2400]
),
...sp(1),

h2("5.3 Ce qui a bien fonctionné"),
bul("L'architecture en deux passes du NB 1 : la séparation collecte/rendu simplifie l'affichage des métriques globales en temps réel dans la vidéo de sortie."),
bul("Le stride adaptatif du NB 2 : il s'adapte automatiquement à la vitesse de la vidéo et économise du temps de calcul GPU sans réglage manuel."),
bul("La comparaison RAFT vs Farneback sur les mêmes paires de frames avec normalisation [0,1] : la corrélation élevée (>0.85) valide que les deux méthodes détectent les mêmes moments de mouvement."),
bul("La fusion multi-modale en cellule 14 du NB 2 : combiner RAFT, ViT, MiDaS et DeepSORT dans une représentation par objet est une base solide pour une analyse biomécanique avancée."),
bul("Le mécanisme REDETECT_EVERY=15 dans Lucas-Kanade : empêche la dérive des points Shi-Tomasi hors de la ROI sur les longues vidéos."),
...sp(1),

h2("5.4 Limitations identifiées"),
bul("La profondeur MiDaS est relative, pas métrique. L'axe Z de la trajectoire pseudo-3D est en unités arbitraires, non comparables entre frames ni entre vidéos. Un modèle métrique (Depth Anything V2) serait nécessaire pour des mètres réels."),
bul("La résolution du tracker ViT est limitée à 16px (taille d'un patch). Pour un suivi pixel-précis, un algorithme plus fin est nécessaire."),
bul("Le signal RAFT accumulé (trajectoire par intégration des déplacements) dérive sur les longues vidéos par accumulation d'erreurs. Le lissage Savitzky-Golay atténue mais ne corrige pas cette dérive systématique."),
bul("Le chargement de toutes les frames en mémoire dans le NB 2 limite l'analyse à MAX_FRAMES=300 frames sur les configurations avec peu de RAM."),
bul("La configuration Windows avec CUDA a été la principale source de friction : Python 3.14, torchaudio, git absent, liens expirés. Un environnement conda dédié aurait évité la majorité de ces conflits."),
...sp(1),
pb(),

// ── SECTION 6 ─────────────────────────────────────────────────────────────
h1("6. Perspectives"),
h2("6.1 Extensions directement exploitables"),
bul("Depth Anything V2 Metric Indoor : remplacer MiDaS par un modèle de profondeur métrique pour obtenir un axe Z en mètres réels, rendant les trajectoires 3D pleinement quantitatives et comparables."),
bul("Calibration caméra OpenCV (calibrateCamera avec damier) : combiner la matrice intrinsèque K avec la profondeur métrique pour convertir les trajectoires de pixels en millimètres réels."),
bul("StrongSORT en remplacement de DeepSORT : meilleure gestion des occultations longues et des identités, avec la même interface d'utilisation."),
bul("SAM2 (Meta) pour le masquage du sujet : appliquer le masque de segmentation sur les frames avant RAFT, pour calculer le flux uniquement sur le sujet et éliminer toute contamination par le fond."),
...sp(1),

h2("6.2 Applications envisageables"),
bul("Analyse biomécanique sportive : coupler avec une application mobile pour filmer les athlètes et générer des rapports d'analyse en temps réel (reps, cadence, amplitude, symétrie, fatigue)."),
bul("Rééducation physique : suivre la progression d'un patient sur plusieurs semaines, comparer les métriques de mouvement avec les sessions précédentes via DTW (Dynamic Time Warping)."),
bul("Contrôle qualité industriel : analyser le mouvement répétitif d'opérateurs ou de robots pour détecter des anomalies de positionnement ou des dérives au fil du temps."),
...sp(1),
pb(),

// ── SECTION 7 ─────────────────────────────────────────────────────────────
h1("7. Inventaire des livrables"),
makeTable(
  ["Fichier","Type","Contenu"],
  [
    ["optical_flow_version_plus.ipynb","Notebook Python","Pipeline classique : 14 cellules, Farneback, LK, MOG2, dashboard"],
    ["test_stride.ipynb","Notebook Python","Pipeline deep learning : 15 cellules, RAFT, ViT, MiDaS, DeepSORT"],
    ["resultat.mp4","Vidéo","Vidéo annotée NB1 avec signal en incrustation et tracker CSRT"],
    ["resultat_couleurs.mp4","Vidéo","Side-by-side original + flux HSV coloré (NB1)"],
    ["resultat_bgs.mp4","Vidéo","Side-by-side original + masque foreground MOG2 (NB1)"],
    ["raft_side_by_side.mp4","Vidéo","Side-by-side original + flux RAFT HSV (NB2)"],
    ["resultat_deepsort.mp4","Vidéo","Vidéo annotée avec tracks DeepSORT et YOLOv8 (NB2)"],
    ["frames_output.csv","CSV","Signal brut par frame exporté depuis NB1 (pandas)"],
    ["trajectoire_3d.html","HTML","Visualisation Plotly interactive de la trajectoire pseudo-3D (NB2)"],
  ],
  [3000,1800,4000]
),
...sp(2),

// ── CONCLUSION ────────────────────────────────────────────────────────────
h1("8. Conclusion"),
p("Ce projet illustre la progression naturelle d'un projet de vision par ordinateur : partir de méthodes classiques bien comprises, identifier leurs limites concrètes, et les remplacer progressivement par des approches plus puissantes. Chaque transition — de Farneback dense à Lucas-Kanade sparse, de Lucas-Kanade à RAFT, du tracker pixel au tracker sémantique ViT, du tracking mono-objet au multi-objets DeepSORT — a été motivée par une limitation observée en pratique sur les vidéos testées."),
p("Les deux notebooks constituent une architecture cohérente : le NB 1 pose les fondations classiques et développe l'intuition sur le signal de mouvement, le NB 2 exploite ces fondations pour les transcender avec le deep learning. La fusion finale (cellule 14 du NB 2) qui combine RAFT, ViT, MiDaS et DeepSORT en un vecteur de features par objet est l'aboutissement logique de cette progression."),
p("Les difficultés d'environnement Windows (Python 3.14, CUDA, liens expirés, DeepSORT string vs int) ont représenté un coût non négligeable mais ont aussi renforcé les compétences de diagnostic et de résolution de problèmes d'infrastructure — compétences aussi importantes que les algorithmes eux-mêmes pour tout projet de deep learning en production."),
callout("Le mécanisme de stride adaptatif automatique du NB 2, développé pour optimiser le calcul RAFT sur RTX 2050, constitue la contribution technique la plus transversale du projet : il rend la pipeline applicable à n'importe quelle vidéo sans réglage manuel, en s'adaptant automatiquement à la vitesse du mouvement filmé.", GREEN, "EAF5F0"),

];

const doc = new Document({
  numbering:{
    config:[
      {reference:"bullets",levels:[{level:0,format:LevelFormat.BULLET,text:"•",alignment:AlignmentType.LEFT,
        style:{paragraph:{indent:{left:720,hanging:360}}}}]},
    ]
  },
  styles:{
    default:{document:{run:{font:"Arial",size:22}}},
    paragraphStyles:[
      {id:"Heading1",name:"Heading 1",basedOn:"Normal",next:"Normal",quickFormat:true,
        run:{size:36,bold:true,font:"Arial",color:BLUE},
        paragraph:{spacing:{before:400,after:200},outlineLevel:0}},
      {id:"Heading2",name:"Heading 2",basedOn:"Normal",next:"Normal",quickFormat:true,
        run:{size:28,bold:true,font:"Arial",color:MIDBLUE},
        paragraph:{spacing:{before:280,after:140},outlineLevel:1}},
      {id:"Heading3",name:"Heading 3",basedOn:"Normal",next:"Normal",quickFormat:true,
        run:{size:24,bold:true,font:"Arial",color:DGRAY},
        paragraph:{spacing:{before:200,after:100},outlineLevel:2}},
    ]
  },
  sections:[{
    properties:{
      page:{
        size:{width:11906,height:16838},
        margin:{top:1134,right:1134,bottom:1134,left:1134}
      }
    },
    headers:{
      default:new Header({children:[
        new Paragraph({
          border:{bottom:{style:BorderStyle.SINGLE,size:4,color:MIDBLUE,space:4}},
          children:[new TextRun({text:"Analyse de Mouvement Vidéo — De l'Optical Flow Classique au Deep Learning",
            font:"Arial",size:18,color:DGRAY})]
        })
      ]})
    },
    footers:{
      default:new Footer({children:[
        new Paragraph({
          border:{top:{style:BorderStyle.SINGLE,size:4,color:MIDBLUE,space:4}},
          tabStops:[{type:TabStopType.RIGHT,position:8500}],
          children:[
            new TextRun({text:"Amine Terbouche — Mai 2026",font:"Arial",size:18,color:DGRAY}),
            new TextRun({text:"\t",font:"Arial",size:18}),
          ]
        })
      ]})
    },
    children
  }]
});

Packer.toBuffer(doc).then(buf=>{
  fs.writeFileSync("/home/claude/rapport_final/rapport_notebooks.docx",buf);
  console.log("✓ rapport_notebooks.docx généré");
});
