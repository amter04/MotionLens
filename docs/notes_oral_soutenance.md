# Notes pour l'oral de soutenance

Maintenant que le pipeline classique est posé, on a identifié trois limites concrètes qui nous ont poussés vers le deep learning.
Farnebäck — Gunnar Farnebäck, flux optique par approximation polynomiale — repose sur des hypothèses de régularité locale. Ça tient bien sur des mouvements simples, mais dès qu'on a des bords francs ou des occultations, le flux devient inexact. La réponse c'est RAFT. CSRT et KCF — deux trackers par filtre de corrélation — suivent des pixels sans comprendre ce qu'ils suivent. Dès que l'objet change d'apparence, ça lâche. La réponse c'est ViT. Et enfin nos métriques sont purement 2D — MiDaS nous donne une profondeur relative pour construire un axe Z.


RAFT fonctionne en 4 étapes : un encodeur ResNet qui compresse les deux frames en features essentielles, un volume de corrélation 4D qui compare chaque pixel de la frame t avec tous ceux de la frame t+1 — toutes les hypothèses de déplacement sont stockées là-dedans — puis un GRU qui interroge ce volume 12 fois de suite pour affiner progressivement le flux, et enfin un champ subpixel qui exprime le résultat avec une précision inférieure au pixel. Le tout enchaîné : on compresse, on compare, on converge, on précise. Le problème c'est que c'est lent sur chaque paire de frames.

On a donc développé le stride adaptatif — c'est la contribution originale de ce pipeline. La motivation vient d'une observation simple : sur des vidéos lentes, les frames se ressemblent beaucoup d'une à l'autre — calculer le flux sur chaque paire, c'est refaire le même travail pour presque rien. Donc on mesure la différence L1 médiane entre les frames, et on choisit automatiquement un stride pour que chaque paire traitée ait un niveau de changement suffisant — on saute les frames trop similaires. Résultat : entre 2 et 8 fois moins de paires à calculer pour une précision identique.

👉 Montre ici le side-by-side Farnebäck vs RAFT (figure 6.2) :
"Sur cette frame de Jumping Rope, vous voyez que Farnebäck génère des artefacts sur les bords du corps, là où RAFT isole proprement le sujet.

ViT — Vision Transformer, attention multi-têtes sur patches d'image — découpe chaque frame en patches 16×16 et suit la ROI par similarité cosinus. Robuste aux changements de posture contrairement à CSRT. MiDaS — Mixed Dataset Supervision, estimation monoculaire de profondeur — donne une profondeur relative par frame. Combiné à ViT, ça donne une trajectoire pseudo-3D.


Et pour finir sur ce slide, on a une fusion multi-modale avec DeepSORT — tracker multi-objets par association apparence et mouvement : pour chaque objet tracké, on combine magnitude RAFT, profondeur MiDaS et similarité ViT en un seul vecteur de features par frame

BlazePose détecte 33 landmarks par frame en temps réel. Ce qui est intéressant ici c'est que le signal qu'on récupère est purement géométrique. Peu importe si la personne porte un t-shirt noir ou blanc, si la pièce est bien éclairée ou non : le signal reste stable. C'est une robustesse que le flux optique seul ne garantit pas.

Le problème avec une corrélation classique c'est qu'elle est rigide temporellement. Si quelqu'un fait le même geste mais un peu plus lentement à la fin parce qu'il fatigue, la corrélation le rate. DTW s'étire et se compresse pour aligner les formes — il cherche la similarité structurelle, pas la coïncidence pixel par pixel dans le temps.
"Sur le graphe, les zones vertes montrent les fenêtres où le DTW score descend sous le seuil — c'est là qu'une répétition a été détectée. Le signal orange c'est le pattern de référence, le bleu c'est le signal observé en direct."

Ces deux méthodes ensemble donnent un compteur de reps robuste aux variations de rythme et d'apparence. 
