from pathlib import Path

import gradio as gr

from model_utils import load_model, predict
from gradcam_utils import gradcam_overlay, looks_like_xray

BASE = Path(__file__).parent
model, cfg = load_model(BASE / "best_model.pt", BASE / "config.json")
THRESHOLD = 0.55   # choisi sur la validation (partie 3)
IMG_H = "44vh"     # hauteur des deux images : "40vh" si ça déborde, "48vh" si tu as de la place


def fr(x, digits=1):
    """Format français : virgule décimale."""
    return f"{x:.{digits}f}".replace(".", ",")


# ---------- Thème et style ----------
THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"],
).set(
    body_background_fill="#EEF2F4",
    body_background_fill_dark="#EEF2F4",
    block_background_fill="#FFFFFF",
    block_background_fill_dark="#FFFFFF",
    button_primary_background_fill="#0F5C63",
    button_primary_background_fill_hover="#0B484E",
    button_primary_text_color="#FFFFFF",
)

CSS = """
.gradio-container { max-width: 1300px !important; margin: 0 auto; padding: .7rem 1.2rem !important; }
footer { display: none !important; }

#top { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; align-items: center; }
#top h1 { font-size: 1.55rem; font-weight: 600; color: #0F3D44; margin: 0; line-height: 1.2; }
#top p  { font-size: .95rem; color: #4A5B66; margin: .25rem 0 0; }
#warning { border-left: 4px solid #B45309; background: #FFF7E8; color: #5B3A0A;
           padding: .6rem .9rem; border-radius: 6px; font-size: .9rem; line-height: 1.4; }
@media (max-width: 800px) { #top { grid-template-columns: 1fr; } }

.viewer { background: #0F1A22 !important; border-radius: 10px; }

.result { border: 1px solid; border-radius: 12px; padding: .9rem 1.2rem; height: 100%; }
.result .verdict { font-size: 1.2rem; font-weight: 600; }
.result .prob-value { font-size: 2.1rem; font-weight: 600; font-variant-numeric: tabular-nums; }
.result .prob-label { margin-left: .5rem; color: #4A5B66; font-size: .95rem; }
.result .note { margin: .5rem 0 0; font-size: .9rem; color: #5B3A0A; }

.result.pos { background: #FDF1EF; border-color: #E2A39B; }
.result.pos .verdict { color: #9B2218; }
.result.pos .gauge-fill { background: #B42318; }
.result.neg { background: #EFF8F4; border-color: #9CCDB9; }
.result.neg .verdict { color: #14684A; }
.result.neg .gauge-fill { background: #1B7F5C; }
.result.empty { background: #F7F9FA; border: 1px dashed #B8C4CC; color: #5B6B76;
                font-size: 1rem; line-height: 1.5; display: flex; align-items: center; }

.gauge { position: relative; height: 10px; border-radius: 999px; background: #D9E1E6;
         margin: .8rem 0 .4rem; }
.gauge-fill { height: 100%; border-radius: 999px; }
.gauge-tick { position: absolute; top: -5px; width: 2px; height: 20px; background: #14202A; }
.gauge-legend { font-size: .85rem; color: #4A5B66; }
"""

# ---------- Textes ----------
HEADER = """
<div id="top">
  <div>
    <h1>Détection de pneumonie sur radiographie thoracique</h1>
    <p>Chargez une radiographie de face, puis cliquez sur « Analyser ».</p>
  </div>
  <div id="warning"><strong>Prototype pédagogique d'aide à la décision.</strong>
    Ce n'est pas un dispositif médical : il ne remplace pas l'avis d'un professionnel de santé.
    Entraîné uniquement sur des radiographies pédiatriques.</div>
</div>
"""

EMPTY = ("<div class='result empty'><div>Aucun résultat pour le moment.<br>"
         "Chargez une radiographie (JPEG ou PNG), puis cliquez sur « Analyser ».</div></div>")

ABOUT = """
**Modèle** : DenseNet121 (apprentissage par transfert), jeu de données public
*Chest X-Ray Images (Pneumonia)*. Seuil de décision : 0,55, choisi sur la validation.

**Test (880 images)** : sensibilité 96,1 %, spécificité 95,4 %, précision 98,2 %,
AUC 0,992 (11 fausses alertes, 25 pneumonies manquées).

**Limites** : un seul centre, population pédiatrique. Le modèle peut se tromper avec une
grande confiance. La carte Grad-CAM est indicative : elle ne se concentre pas toujours sur
les poumons et ne prouve pas la présence d'une maladie.
"""


def result_html(p, threshold):
    positive = p >= threshold
    css = "pos" if positive else "neg"
    title = "Signes évocateurs de pneumonie" if positive else "Pas de signe de pneumonie détecté"
    note = ""
    if abs(p - threshold) < 0.15:
        note = "<p class='note'>Résultat proche du seuil : interprétation incertaine.</p>"
    return f"""
    <div class="result {css}">
      <div class="verdict">{title}</div>
      <div>
        <span class="prob-value">{fr(p * 100)} %</span>
        <span class="prob-label">probabilité estimée de pneumonie</span>
      </div>
      <div class="gauge">
        <div class="gauge-fill" style="width:{p * 100:.1f}%"></div>
        <div class="gauge-tick" style="left:{threshold * 100:.1f}%"></div>
      </div>
      <div class="gauge-legend">Le trait noir marque le seuil de décision ({fr(threshold, 2)}).</div>
      {note}
    </div>
    """


def analyze(image, threshold):
    if image is None:
        raise gr.Error("Aucune image chargée. Ajoutez une radiographie thoracique (JPEG ou PNG).")
    if not looks_like_xray(image):
        raise gr.Error("Cette image ne ressemble pas à une radiographie (elle est en couleur). "
                       "Chargez une radiographie thoracique de face.")
    try:
        p = float(predict([image], model, cfg)[0, 1])
        overlay = gradcam_overlay(image, model, cfg, target_class=1)
    except Exception:
        raise gr.Error("Impossible d'analyser ce fichier. Utilisez une image JPEG ou PNG valide.")
    return result_html(p, threshold), overlay


def reset():
    return None, THRESHOLD, EMPTY, None


with gr.Blocks(title="Détection de pneumonie", theme=THEME, css=CSS) as demo:
    gr.HTML(HEADER)

    # Ligne 1 : les deux images, côte à côte
    with gr.Row(equal_height=True):
        inp = gr.Image(type="pil", label="Radiographie (JPEG ou PNG)", height=IMG_H,
                       sources=["upload"], elem_classes="viewer")
        out_cam = gr.Image(label="Carte de chaleur Grad-CAM (zones chaudes = signes évocateurs)",
                           height=IMG_H, interactive=False, elem_classes="viewer")

    # Ligne 2 : commandes à gauche, résultat à droite
    with gr.Row(equal_height=True):
        with gr.Column():
            thr = gr.Slider(0.05, 0.95, value=THRESHOLD, step=0.05, label="Seuil de décision",
                            info="Plus bas : moins de pneumonies manquées, plus de fausses alertes.")
            with gr.Row():
                btn = gr.Button("Analyser", variant="primary", scale=2)
                clear = gr.Button("Effacer", scale=1)
        out_html = gr.HTML(EMPTY)

    with gr.Accordion("À propos du modèle et de ses limites", open=False):
        gr.Markdown(ABOUT)

    btn.click(analyze, [inp, thr], [out_html, out_cam])
    clear.click(reset, None, [inp, thr, out_html, out_cam])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)