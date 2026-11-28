"""MedSeg Studio - web interface (Streamlit).

Run from the project root:  streamlit run app/streamlit_app.py
The interface only orchestrates and displays; all processing lives in src/medseg.
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

_PROJECT_DIRS = tuple(os.path.normcase(str(ROOT / d)) + os.sep for d in ("app", "src"))
_LOADED_AT = "_medseg_loaded_at"


def _project_modules() -> dict[str, object]:
    """Modules imported from app/ or src/ (this script itself excluded)."""
    found = {}
    for name, mod in list(sys.modules.items()):
        path = getattr(mod, "__file__", None)
        if name != "__main__" and path and os.path.normcase(os.path.abspath(path)).startswith(_PROJECT_DIRS):
            found[name] = mod
    return found


def _forget_stale_project_modules() -> None:
    """Re-import the project modules when their source changed on disk.

    Streamlit re-reads this script at every run, but the modules it imports stay cached in
    ``sys.modules``. Streamlit Community Cloud runs without a file watcher, so after a git push
    the new script ran against the previous ``components.py`` (AttributeError on a name the
    push had added) until the app was rebooted. If any project module is older than its file,
    all of them are dropped, so that the imports below load one consistent, up-to-date version.
    Cached results are kept: Streamlit keys them on the function's source, not on its object.
    """
    modules = _project_modules()
    stale = any(
        os.path.getmtime(mod.__file__) > getattr(mod, _LOADED_AT, math.inf)
        for mod in modules.values()
        if os.path.exists(mod.__file__)
    )
    if stale:
        for name in modules:
            del sys.modules[name]


def _stamp_project_modules() -> None:
    now = time.time()
    for mod in _project_modules().values():
        if not hasattr(mod, _LOADED_AT):
            setattr(mod, _LOADED_AT, now)


_forget_stale_project_modules()


def _check_dependencies() -> None:
    """Fail with an actionable message instead of a bare ModuleNotFoundError.

    The usual cause is launching the global ``streamlit`` command while the packages were
    installed in another interpreter (e.g. a virtual environment): always launch with
    ``python -m streamlit`` from the environment that holds requirements.txt (run.bat / run.sh).
    """
    import importlib.util

    required = {"cv2": "opencv-python-headless", "skimage": "scikit-image", "sklearn": "scikit-learn",
                "scipy": "scipy", "pandas": "pandas", "altair": "altair", "matplotlib": "matplotlib"}
    missing = [pkg for mod, pkg in required.items() if importlib.util.find_spec(mod) is None]
    if missing:
        import streamlit as st

        st.set_page_config(page_title="MedSeg Studio · dépendances manquantes", page_icon=":material/build:")
        st.error(f"Paquets manquants dans l'interpréteur Python utilisé : {', '.join(missing)}")
        st.markdown(
            f"Interpréteur actuel : `{sys.executable}`\n\n"
            "Installez les dépendances **dans cet interpréteur** puis relancez :\n"
            f"```\n\"{sys.executable}\" -m pip install -r requirements.txt -r requirements-dl.txt\n```\n"
            "Ou utilisez `run.bat` (Windows) / `run.sh` (Linux, macOS), qui créent un environnement "
            "`.venv` et lancent l'application avec `python -m streamlit` (même interpréteur garanti)."
        )
        st.stop()


_check_dependencies()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import components as ui  # noqa: E402
from medseg import visualization as viz  # noqa: E402
from medseg.evaluation import compare_images, dice  # noqa: E402
from medseg.export import build_results_zip, png_bytes, rows_to_csv  # noqa: E402
from medseg.io import align_mask, describe_image, load_image, load_mask  # noqa: E402
from medseg.io.metadata import histogram  # noqa: E402
from medseg.pipeline import SegmentationResult, metrics_table  # noqa: E402
from medseg.registry import CLASSICAL, PREPROCESSING, SHARED_POSTPROCESSING, methods_table  # noqa: E402
from medseg.samples import load_catalog  # noqa: E402
from medseg.segmentation.deep import discover_model_cards, tensorflow_available  # noqa: E402

_stamp_project_modules()

SAMPLES_DIR = ROOT / "data" / "samples"
MODELS_DIR = ROOT / "models"
CONTOUR_COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
                  (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212)]

st.set_page_config(page_title="MedSeg Studio · imagerie médicale", page_icon=":material/biotech:", layout="wide")
ASSETS = Path(__file__).resolve().parent / "assets"
st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")


@st.cache_data(show_spinner=False)
def read_file(path: str) -> bytes:
    return Path(path).read_bytes()


# ======================================================================================
# Sidebar: pipeline configuration
# ======================================================================================
catalog = load_catalog(SAMPLES_DIR)
sample = None
loaded = None
gt_source = None

with st.sidebar:
    st.caption("Comparer les méthodes de segmentation d'images médicales : approches classiques vs deep learning, "
               "métriques à l'appui.")

    st.subheader("1 · Image", divider="gray")
    mode = st.radio("Source", ["Exemple des TPs", "Importer une image"], horizontal=True, label_visibility="collapsed")
    if mode == "Exemple des TPs" and catalog:
        labels = {s.id: s.label for s in catalog}
        default_idx = next((i for i, s in enumerate(catalog) if s.id == "frame442"), 0)
        sid = st.selectbox("Image d'exemple", list(labels), index=default_idx, format_func=labels.get)
        sample = next(s for s in catalog if s.id == sid)
        loaded = load_image(read_file(str(sample.image)), name=sample.image.name)
        gt_source = read_file(str(sample.mask)) if sample.mask else None
        image_id = f"sample:{sample.id}"
    else:
        up = st.file_uploader("Image (PNG, JPG, BMP, TIFF)", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
        gt_up = st.file_uploader("Vérité terrain (masque binaire, optionnel)", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
        if up is not None:
            try:
                loaded = load_image(up.getvalue(), name=up.name)
            except ValueError as exc:
                st.error(str(exc))
        gt_source = gt_up.getvalue() if gt_up is not None else None
        image_id = f"upload:{up.name}:{up.size}" if up is not None else "none"

    use_gt = False
    if gt_source is not None:
        use_gt = st.toggle("Évaluer avec la vérité terrain", value=True)

    # Apply the per-image preset of the shared post-processing when the image changes.
    if st.session_state.get("_image_id") != image_id:
        st.session_state["_image_id"] = image_id
        ui.reset_params(SHARED_POSTPROCESSING, "shared", sample.preset if sample else {})

    st.subheader("2 · Prétraitement", divider="gray")
    pre_keys = st.multiselect(
        "Étapes, appliquées dans l'ordre de sélection", list(PREPROCESSING), default=["median"],
        format_func=lambda k: PREPROCESSING[k].label,
    )
    pre_params = {}
    for k in pre_keys:
        spec = PREPROCESSING[k]
        with st.expander(spec.label):
            st.markdown(f"{ui.origin_badge(spec.origin, spec.from_tp)} {spec.description}")
            pre_params[k] = ui.render_params(spec, "pre")

    st.subheader("3 · Segmentation conventionnelle", divider="gray")
    cl_keys = st.pills(
        "Méthodes", list(CLASSICAL), selection_mode="multi",
        default=["otsu", "kmeans", "meanshift", "watershed", "chanvese"],
        format_func=lambda k: CLASSICAL[k].label,
    ) or []
    cl_params = {}
    for k in cl_keys:
        spec = CLASSICAL[k]
        with st.expander(spec.label):
            st.markdown(f"{ui.origin_badge(spec.origin, spec.from_tp)} {spec.description}")
            cl_params[k] = ui.render_params(spec, "cls")
    with st.expander("Post-traitement commun", icon=":material/tune:"):
        st.caption("Appliqué à l'identique à toutes les méthodes classiques (TP3 ex.3 + ouverture TP2) : "
                   "sélection de la région cible → champ utile → ouverture → composantes connexes.")
        shared = {p.name: ui.render_param(p, "shared") for p in SHARED_POSTPROCESSING}

    st.subheader("4 · Deep learning", divider="gray")
    cards = discover_model_cards(MODELS_DIR)
    available = [c for c in cards if c.has_weights]
    missing = [c for c in cards if not c.has_weights]
    tf_ok = tensorflow_available()
    dl_ids: list[str] = []
    if not tf_ok:
        st.warning("TensorFlow n'est pas installé : segmentation DL désactivée.", icon=":material/warning:")
    elif not available:
        st.info("Aucun modèle avec poids. Voir l'onglet « Modèles DL ».")
    else:
        dl_ids = st.pills("Modèles", [c.id for c in available], selection_mode="multi",
                          default=[c.id for c in available if c.selected_by_default],
                          format_func=lambda i: next(c.name for c in cards if c.id == i)) or []
    if missing:
        st.caption("Poids absents : " + ", ".join(c.name for c in missing) + " → onglet « Modèles DL ».")
    dl_threshold = st.slider("Seuil de décision", 0.05, 0.95, 0.5, 0.05, help="TP4 : 0,5")
    dl_on_pre = st.toggle(
        "Appliquer le prétraitement à l'entrée du modèle", value=False,
        help="Désactivé par défaut : le U-Net a été entraîné sur des images brutes ; "
             "un prétraitement crée un décalage de distribution.",
    )

# ======================================================================================
# Main page
# ======================================================================================
HERO_TITLE = "Quelle méthode segmente le mieux votre image ?"
HERO_SUB = ("Réglez le prétraitement, lancez les méthodes classiques (TP2, TP3) et le U-Net (TP4), "
            "puis comparez-les sur Dice, IoU, distances de Hausdorff et temps de calcul.")

if loaded is None:
    st.html(ui.hero(HERO_TITLE, HERO_SUB, [("Étape 1", "choisissez ou importez une image")]))
    st.info("Choisissez une image d'exemple ou importez une image dans le panneau de gauche.", icon=":material/upload:")
    st.html(ui.FOOTER)
    st.stop()

image = loaded.image
gt = None
if gt_source is not None and use_gt:
    try:
        gt = align_mask(load_mask(gt_source), image.shape[:2])
    except ValueError as exc:
        st.error(f"Vérité terrain illisible : {exc}")

# ---- computations (cached per image + parameters) ------------------------------------
errors: list[str] = []
with st.spinner("Traitement en cours…"):
    pre_img, steps = ui.cached_preprocessing(image, tuple((k, ui.freeze(pre_params[k])) for k in pre_keys))
    results: list[SegmentationResult] = []
    for k in cl_keys:
        try:
            results.append(ui.cached_classical(pre_img, k, ui.freeze(cl_params[k]), ui.freeze(shared)))
        except Exception as exc:  # noqa: BLE001 - shown to the user, others keep running
            errors.append(f"{CLASSICAL[k].label} : {exc}")
    for cid in dl_ids:
        card = next(c for c in cards if c.id == cid)
        try:
            inp = pre_img if dl_on_pre else image
            res = ui.cached_deep(inp, cid, card.weights_path.stat().st_mtime, dl_threshold, card)
            if card.is_demo and sample is not None and sample.in_demo_training:
                # never mutate a cached object: work on a copy
                res = replace(res, label=f"⚠ {res.label} (vu à l'entraînement)", info={**res.info, "in_sample": True}, warnings=[
                    *res.warnings, "Cette image a servi à entraîner le modèle de démonstration : "
                    "son score est un score d'entraînement, pas de généralisation."])
            results.append(res)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{card.name} : {exc}")
    if sample is not None and sample.tp4_prediction is not None and sample.tp4_prediction.is_file():
        results.append(SegmentationResult(
            key="tp4_saved", label="U-Net TP4 50 ép. (prédiction du notebook)", kind="Référence TP4",
            origin="TP4_IM.ipynb, cellule 37", mask=align_mask(load_mask(sample.tp4_prediction), image.shape[:2]),
            seconds=math.nan, params={},
            warnings=["Prédiction enregistrée du vrai modèle du TP4 (non recalculée) ; temps non mesuré."],
        ))
for e in errors:
    st.error(e, icon=":material/error:")

rows = metrics_table(results, gt)
mdf = ui.metrics_dataframe(rows)

# ---- headline -------------------------------------------------------------------------
h, w = image.shape[:2]
chips = [
    ("Image", loaded.name),
    ("Modalité", sample.modality if sample is not None else f"image importée {w}×{h}"),
    ("Vérité terrain", "oui" if gt is not None else "non"),
    ("Prétraitement", " → ".join(PREPROCESSING[k].label for k in pre_keys) or "aucun"),
]
st.html(ui.hero(HERO_TITLE, HERO_SUB, chips))

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Image ({'couleur' if image.ndim == 3 else 'niveaux de gris'})", f"{w} × {h}", border=True)
n_cl = sum(r.kind == "Classique" for r in results)
c2.metric("Méthodes comparées", len(results), border=True,
          help=f"{n_cl} classique(s), {len(results) - n_cl} deep learning ou référence")
fair = [r.label for r in results if not r.info.get("in_sample")]
if gt is not None and fair:
    best = mdf.loc[fair, "Dice"].idxmax()
    c3.metric(f"Meilleur Dice · {best}", f"{mdf.loc[best, 'Dice']:.3f}", border=True,
              help="Les résultats marqués ⚠ (image vue à l'entraînement) sont exclus.")
    c4.metric("Vérité terrain", f"{int(gt.sum()):,} px".replace(",", " "), border=True,
              help=f"{100 * gt.mean():.2f} % de l'image")
else:
    c3.metric("Meilleur Dice", "-", border=True, help="Pas de vérité terrain : importez un masque pour l'obtenir.")
    c4.metric("Vérité terrain", "aucune", border=True)

tabs = st.tabs([":material/image: Image", ":material/auto_fix_high: Prétraitement", ":material/layers: Segmentations",
                ":material/leaderboard: Comparaison", ":material/download: Export", ":material/neurology: Modèles DL",
                ":material/menu_book: Méthodes & TPs"])

# ---- Image --------------------------------------------------------------------------
with tabs[0]:
    left, right = st.columns([3, 2], gap="large")
    with left:
        show_gt = gt is not None and st.toggle("Superposer la vérité terrain", value=True)
        disp = viz.overlay_mask(image, gt, viz.PALETTE["gt"], 0.35) if show_gt else image
        st.image(disp, width="stretch", caption=loaded.name)
    with right:
        if sample is not None:
            with st.container(border=True):
                st.markdown(f":material/stethoscope: **Modalité** · {sample.modality}")
                st.markdown(f":material/source: **Provenance** · {sample.source}")
                st.caption(sample.notes)
        meta = describe_image(loaded)
        st.markdown("##### :material/info: Métadonnées")
        st.dataframe(pd.DataFrame({"Propriété": list(meta.keys()), "Valeur": [str(v) for v in meta.values()]}),
                     width="stretch", hide_index=True)
        st.markdown("##### :material/bar_chart: Histogramme des intensités (TP1)")
        st.altair_chart(ui.histogram_chart(histogram(image)), width="stretch")

# ---- Preprocessing ---------------------------------------------------------------------
with tabs[1]:
    if not steps:
        st.info("Aucun prétraitement sélectionné : les méthodes travaillent sur l'image brute.")
    else:
        cols = st.columns(min(len(steps) + 1, 4))
        cols[0].image(image, caption="Originale", width="stretch")
        for i, s in enumerate(steps, start=1):
            cols[i % len(cols)].image(s.image, caption=f"{i}. {s.label} · {ui.fmt_seconds(s.seconds)}", width="stretch")
        st.markdown("##### Effet mesuré par rapport à l'image originale (mesures de similarité du TP5)")
        sim_rows = []
        for i, s in enumerate(steps, start=1):
            sim = compare_images(image, s.image)
            sim_rows.append({"Étape": f"{i}. {s.label}", **sim, "Temps (s)": s.seconds,
                             "Paramètres": ", ".join(f"{k}={v}" for k, v in s.params.items())})
        st.dataframe(pd.DataFrame(sim_rows).set_index("Étape").style.format(
            {"Corrélation": "{:.4f}", "EQM": "{:.1f}", "PSNR (dB)": "{:.2f}", "IMN": "{:.4f}", "Temps (s)": "{:.4f}"}),
            width="stretch")
        st.caption("Corrélation / IMN élevées et EQM faible = image peu modifiée. Pour évaluer un débruitage, "
                   "ajoutez d'abord l'étape « Bruit gaussien (test) » puis un filtre, et comparez les lignes.")

# ---- Segmentations ---------------------------------------------------------------------
with tabs[2]:
    if not results:
        st.info("Sélectionnez au moins une méthode dans le panneau de gauche.")
    else:
        views = ["Superposition", "Masque binaire", "Régions avant post-traitement"]
        if gt is not None:
            views.insert(1, "Erreurs (VP / FP / FN)")
        cc1, cc2 = st.columns([2, 1])
        view = cc1.segmented_control("Affichage", views, default="Superposition", key="seg_view") or "Superposition"
        alpha = cc2.slider("Transparence du masque", 0.0, 1.0, 0.45, 0.05)
        if view.startswith("Erreurs"):
            st.caption(":green[■] vrais positifs · :red[■] faux positifs · :blue[■] faux négatifs")
        grid = st.columns(3, gap="medium")
        panels: list[tuple[str, np.ndarray, str, str]] = []
        if gt is not None:
            panels.append(("Vérité terrain", viz.overlay_mask(image, gt, viz.PALETTE["gt"], alpha),
                           ":green-badge[:material/verified: Référence]", "Masque annoté"))
        for r in results:
            if view == "Masque binaire":
                pic = viz.mask_to_png_array(r.mask)
            elif view.startswith("Erreurs"):
                pic = viz.error_map(image, r.mask, gt, alpha)
            elif view.startswith("Régions"):
                if r.labels is not None:
                    pic = viz.recolor_labels(r.labels, pre_img)
                    pic[viz.label_edges(r.labels)] = (255, 0, 0)
                elif r.probability is not None:
                    pic = viz.probability_heatmap(r.probability)
                else:
                    pic = viz.mask_to_png_array(r.mask)
            else:
                pic = viz.overlay_mask(image, r.mask, viz.PALETTE["mask"], alpha)
            badges = [ui.KIND_BADGES.get(r.kind, f":gray-badge[{r.kind}]")]
            if gt is not None:
                badges.append(ui.score_badge("Dice", dice(r.mask, gt)))
            if not math.isnan(r.seconds):
                badges.append(f":gray-badge[:material/timer: {ui.fmt_seconds(r.seconds)}]")
            panels.append((r.label, pic, " ".join(badges), r.origin))
        for i, (title, pic, badges, cap) in enumerate(panels):
            with grid[i % 3].container(border=True):
                st.markdown(f"**{title}**  \n{badges}")
                st.image(pic, caption=cap, width="stretch")
        for r in results:
            for n in r.warnings:
                st.warning(f"**{r.label}** — {n}", icon=":material/warning:")
        if view.startswith("Régions"):
            st.caption("Méthodes classiques : régions recolorées par leur couleur moyenne et contours (TP3) ; "
                       "deep learning : carte de probabilité.")

# ---- Comparison ------------------------------------------------------------------------
with tabs[3]:
    if not results:
        st.info("Aucun résultat à comparer.")
    else:
        if gt is None:
            st.info("Pas de vérité terrain : seules l'aire et le temps sont comparés, ainsi que l'accord "
                    "entre méthodes (comme au TP3, EX3). Importez un masque pour obtenir Dice, IoU, précision, "
                    "rappel et distances de Hausdorff.", icon=":material/info:")
        st.markdown("##### :material/table_chart: Tableau des métriques" + (" · classé par Dice" if gt is not None else ""))
        view, colcfg = ui.metrics_table_view(mdf)
        st.dataframe(view, column_config=colcfg, width="stretch", hide_index=True)
        st.markdown(ui.TYPE_LEGEND, unsafe_allow_html=True)
        if gt is not None:
            a, b = st.columns(2, gap="large")
            with a.container(border=True):
                st.markdown("**Dice** · plus haut = meilleur")
                st.altair_chart(ui.bar_chart(mdf, "Dice", "Dice"), width="stretch")
            if mdf["HD95 (px)"].notna().any():
                with b.container(border=True):
                    st.markdown("**HD95** · plus bas = meilleur")
                    st.altair_chart(ui.bar_chart(mdf, "HD95 (px)", "HD95 (px)", ".1f", ascending=True), width="stretch")
        timed_df = mdf[mdf["Temps (s)"].notna()] if "Temps (s)" in mdf else mdf
        if len(timed_df):
            with st.container(border=True):
                st.markdown("**Temps d'exécution** · plus bas = plus rapide")
                st.altair_chart(ui.bar_chart(timed_df, "Temps (s)", "Secondes", ".2f", ascending=True), width="stretch")
        st.caption("Temps mesurés avec time.perf_counter ; méthodes classiques : méthode + post-traitement ; "
                   "DL : redimensionnement + inférence CPU. Résultats mis en cache : le temps affiché est celui "
                   "du premier calcul.")
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("##### Contours superposés (TP2, ex.5)")
            sel = {r.label: (r.mask, CONTOUR_COLORS[i % len(CONTOUR_COLORS)]) for i, r in enumerate(results)}
            if gt is not None:
                sel = {"Vérité terrain": (gt, (255, 255, 255)), **sel}
            st.image(viz.overlay_contours(image, sel), width="stretch")
            st.markdown(" ".join(
                f"<span style='color:rgb{c};font-size:1.2em'>■</span> {name}&nbsp;&nbsp;" for name, (_, c) in sel.items()
            ), unsafe_allow_html=True)
        with right:
            st.markdown("##### Accord entre méthodes (Dice deux à deux)")
            names = [r.label for r in results]
            agree = pd.DataFrame([[dice(a.mask, b.mask) for b in results] for a in results], index=names, columns=names)
            st.dataframe(agree.style.format("{:.2f}").background_gradient(cmap="BuGn", vmin=0, vmax=1), width="stretch")
            st.caption("Un accord élevé n'implique pas l'exactitude (TP3, discussion) : deux méthodes peuvent "
                       "se tromper de la même façon.")

# ---- Export ------------------------------------------------------------------------------
with tabs[4]:
    if not results:
        st.info("Aucun résultat à exporter.")
    else:
        config = {
            "preprocessing": [{"step": s.key, "params": s.params} for s in steps],
            "shared_postprocessing": shared,
            "deep_learning": {"threshold": dl_threshold, "on_preprocessed_input": dl_on_pre},
            "ground_truth": gt is not None,
        }
        zip_bytes = build_results_zip(loaded.name, results, rows, config, pre_img if steps else None)
        st.download_button("Télécharger tous les résultats (.zip)", zip_bytes, file_name=f"medseg_{Path(loaded.name).stem}.zip",
                           mime="application/zip", type="primary", icon=":material/download:")
        st.caption("Contenu : un masque PNG (0/255) par méthode, metrics.csv, config.json (tous les paramètres), "
                   "image prétraitée.")
        st.download_button("Tableau des métriques (.csv)", rows_to_csv(rows), file_name="metrics.csv", mime="text/csv",
                           icon=":material/table:")
        st.markdown("##### Masques individuels")
        cols = st.columns(4)
        for i, r in enumerate(results):
            cols[i % 4].download_button(r.label, png_bytes(viz.mask_to_png_array(r.mask)),
                                        file_name=f"{Path(loaded.name).stem}__{r.key.replace(':', '_')}.png",
                                        mime="image/png", key=f"dl_mask_{r.key}", width="stretch")

# ---- Deep models -----------------------------------------------------------------------
with tabs[5]:
    st.markdown("Chaque modèle est décrit par une fiche (`model_card.json`) : **la modalité et les données "
                "d'entraînement déterminent les images sur lesquelles son résultat a un sens.**")
    if not tf_ok:
        st.warning("TensorFlow n'est pas installé (`pip install tensorflow`).")
    for card in cards:
        status = "poids disponibles" if card.has_weights else "poids absents"
        with st.expander(f"{card.name} — {status}", expanded=not card.has_weights or card.is_demo,
                         icon=":material/neurology:"):
            if card.is_demo:
                st.warning("Modèle de démonstration.", icon=":material/science:")
            a, b = st.columns(2)
            a.markdown(f"**Modalité d'entraînement** · {card.modality}")
            a.markdown(f"**Structure segmentée** · {card.target}")
            a.markdown(f"**Données** · {card.training_data}")
            a.markdown(f"**Origine** · {card.origin} · {card.framework}")
            a.markdown(f"**Entrée** · {card.input_size[1]}×{card.input_size[0]}×{card.channels}, {card.normalization}")
            b.markdown("**Entraînement**")
            b.json(card.training, expanded=False)
            b.markdown("**Scores rapportés**")
            b.json(card.reported_metrics, expanded=False)
            if card.limitations:
                st.markdown("**Limites**\n" + "\n".join(f"- {x}" for x in card.limitations))
            if not card.has_weights:
                st.info(f"Fichier attendu : `models/{card.folder.name}/{card.weights}`.")
                up = st.file_uploader(f"Importer les poids ({card.weights})", type=["hdf5", "h5", "keras"],
                                      key=f"weights_{card.id}")
                if up is not None and st.button("Enregistrer", key=f"save_{card.id}", type="primary"):
                    card.weights_path.write_bytes(up.getvalue())
                    st.cache_resource.clear()
                    st.rerun()

# ---- Methods & TPs ---------------------------------------------------------------------
with tabs[6]:
    st.markdown("##### Méthodes intégrées et TP d'origine")
    st.dataframe(pd.DataFrame(methods_table()), width="stretch", hide_index=True)
    st.markdown("""
##### Corrections apportées aux TPs
- **TP2 · watershed** : les marqueurs étaient dérivés de la vérité terrain (y compris la variante « gradient »,
  restreinte par le masque GT dilaté, variable `image_glottis` jamais définie). Ici : marqueurs automatiques (Otsu).
- **TP2 · Otsu** : le rapport juge le seuil d'Otsu « proche » du seuil manuel (28) ; le notebook affiche **116**.
  Les deux seuils ne séparent pas les mêmes classes ; le seuil 28 sert ici à délimiter le champ utile.
- **TP2 · morphologie** : les filtres `rank` étaient appliqués au gris seulement ; ici canal par canal.
- **TP2 · bruit** : tirage sans graine (non reproductible) ; ici graine fixée.
- **TP3** : filtre médian appliqué au seul Mean-Shift (comparaison biaisée) ; ici même prétraitement pour toutes
  les méthodes. Canaux RGB redondants sur une IRM : réduits au gris. `time.time` remplacé par `perf_counter`.
- **TP3 · masque** : la règle « ne touche pas le bord » supprimait la glotte de frame442 (reliée au vignettage) ;
  restriction au champ utile + sélection de la région la plus sombre *dans* ce champ.
- **TP4** : split aléatoire de 100 frames consécutives d'une même vidéo → images de test quasi identiques aux images
  d'entraînement (Dice de test optimiste) ; perte BCE seule → effondrement à 10 époques. Le script
  `scripts/train_unet_tp4.py` propose un split temporel, une perte BCE + Dice et de l'augmentation.
- **Métriques** : divisions par zéro (TP3) gérées ; l'accuracy n'est pas affichée (99,5 % pour un modèle qui ne
  prédit rien, TP4).
""")

st.html(ui.FOOTER)
