"""Streamlit building blocks: widgets generated from the method registry, cached wrappers
around the (pure) processing functions, and small display helpers. No image processing
is implemented here - everything is delegated to the ``medseg`` package."""

from __future__ import annotations

import math
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from medseg.pipeline import run_classical, run_deep, run_preprocessing
from medseg.registry import MethodSpec, ParamSpec
from medseg.segmentation.deep import KerasSegmenter, ModelCard

CHOICE_LABELS = {
    "darkest": "Région la plus sombre",
    "brightest": "Région la plus claire",
    "largest": "La plus grande",
    "all": "Toutes",
}


# --------------------------------------------------------------------------------------
# Widgets generated from the registry
# --------------------------------------------------------------------------------------
def widget_key(prefix: str, name: str) -> str:
    return f"{prefix}::{name}"


def render_param(p: ParamSpec, prefix: str) -> Any:
    key = widget_key(prefix, p.name)
    if key not in st.session_state:
        st.session_state[key] = p.default
    if p.kind == "bool":
        return st.checkbox(p.label, key=key, help=p.help or None)
    if p.kind == "choice":
        return st.selectbox(p.label, p.choices, key=key, help=p.help or None,
                            format_func=lambda v: CHOICE_LABELS.get(v, str(v)))
    if p.kind == "int":
        return st.slider(p.label, int(p.min), int(p.max), step=int(p.step or 1), key=key, help=p.help or None)
    return st.slider(p.label, float(p.min), float(p.max), step=float(p.step or 0.1), key=key, help=p.help or None)


def render_params(spec: MethodSpec, prefix: str) -> dict[str, Any]:
    if not spec.params:
        st.caption("Aucun paramètre.")
        return {}
    return {p.name: render_param(p, f"{prefix}:{spec.key}") for p in spec.params}


def reset_params(params: tuple[ParamSpec, ...], prefix: str, overrides: dict[str, Any] | None = None) -> None:
    overrides = overrides or {}
    for p in params:
        st.session_state[widget_key(prefix, p.name)] = overrides.get(p.name, p.default)


def origin_badge(spec_origin: str, from_tp: bool) -> str:
    return f":green-badge[{spec_origin}]" if from_tp else f":orange-badge[{spec_origin}]"


# --------------------------------------------------------------------------------------
# Cached computations (the cache key includes the image and every parameter)
# The cache is shared by every visitor of a deployed app (one process): the bounds keep it
# well under the memory limit of Streamlit Community Cloud (a classical result holds a
# label map + a mask, ~1.5 MB for a 640x480 image).
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=32)
def cached_preprocessing(image: np.ndarray, steps: tuple[tuple[str, tuple], ...]):
    return run_preprocessing(image, [(k, dict(p)) for k, p in steps])


@st.cache_data(show_spinner=False, max_entries=64)
def cached_classical(image: np.ndarray, key: str, params: tuple, shared: tuple):
    return run_classical(image, key, dict(params), dict(shared))


@st.cache_resource(show_spinner=False)
def load_segmenter(card_id: str, weights_mtime: float, _card: ModelCard) -> KerasSegmenter:
    return KerasSegmenter(_card)


@st.cache_data(show_spinner=False, max_entries=32)
def cached_deep(image: np.ndarray, card_id: str, weights_mtime: float, threshold: float, _card: ModelCard):
    return run_deep(image, load_segmenter(card_id, weights_mtime, _card), threshold)


def freeze(d: dict[str, Any]) -> tuple:
    return tuple(sorted(d.items()))


# --------------------------------------------------------------------------------------
# Display helpers
# --------------------------------------------------------------------------------------
def fmt_seconds(s: float) -> str:
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return "-"
    return f"{s * 1000:.0f} ms" if s < 1 else f"{s:.2f} s"


def metrics_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.set_index("Méthode")


SCORE_COLUMNS = ("Dice", "IoU", "Précision", "Rappel")


def metrics_table_view(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Metrics table for display: best Dice first, scores drawn as bars in [0, 1]."""
    view = df.drop(columns=["Origine"], errors="ignore")
    if "Dice" in view:
        view = view.sort_values("Dice", ascending=False, kind="stable")
    view = view.reset_index()  # displayed with hide_index=True
    if "Temps (s)" in view:
        # NaN (time not measured, e.g. the saved TP4 prediction) would be displayed as "None"
        view["Temps (s)"] = view["Temps (s)"].map(fmt_seconds)
    config: dict[str, Any] = {
        "Méthode": st.column_config.TextColumn("Méthode", width=245, pinned=True),
        "Type": st.column_config.TextColumn("Type"),
        "HD95 (px)": st.column_config.NumberColumn("HD95 (px)", format="%.1f", help="Plus bas = meilleur"),
        "Hausdorff (px)": st.column_config.NumberColumn("Hausdorff (px)", format="%.1f", help="Plus bas = meilleur"),
        "Aire (px)": st.column_config.NumberColumn("Aire (px)", format="%d"),
        "Temps (s)": st.column_config.TextColumn("Temps"),
    }
    for c in SCORE_COLUMNS:
        config[c] = st.column_config.ProgressColumn(c, format="%.3f", min_value=0.0, max_value=1.0,
                                                    help="Plus haut = meilleur", width="small")
    return view, config


def score_badge(name: str, value: float) -> str:
    """Markdown badge coloured by quality (Dice / IoU in [0, 1])."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return f":gray-badge[{name} -]"
    color = "green" if value >= 0.7 else "orange" if value >= 0.4 else "red"
    return f":{color}-badge[{name} {value:.3f}]"


KIND_BADGES = {
    "Classique": ":blue-badge[:material/tune: Classique]",
    "Deep learning": ":orange-badge[:material/neurology: Deep learning]",
    "Référence TP4": ":violet-badge[:material/bookmark: Référence TP4]",
}


def hero(title: str, subtitle: str, chips: list[tuple[str, str]]) -> str:
    """HTML banner at the top of the main page. ``chips`` = [(label, value), ...]."""
    import html

    chip_html = "".join(
        f'<span class="ms-chip"><span class="ms-chip-k">{html.escape(k)}</span>{html.escape(v)}</span>'
        for k, v in chips
    )
    return f"""
<style>
.ms-hero {{ background: radial-gradient(120% 140% at 100% 0%, #14B8A6 0%, #0F766E 38%, #0F1F2B 100%);
  border-radius: 1rem; padding: 1.6rem 1.9rem 1.4rem; color: #F1F6F9; position: relative; overflow: hidden; }}
.ms-hero::after {{ content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
  border-radius: 50%; border: 2px solid rgba(255,255,255,.14); box-shadow: 0 0 0 28px rgba(255,255,255,.04); }}
.ms-eyebrow {{ font-size: .74rem; letter-spacing: .14em; text-transform: uppercase; color: #99F6E4; font-weight: 600; }}
.ms-title {{ font-family: "Plus Jakarta Sans", sans-serif; font-size: 1.85rem; font-weight: 800; line-height: 1.2;
  margin: .35rem 0 .45rem; color: #FFFFFF; }}
.ms-sub {{ font-size: .98rem; color: #CFE3E8; max-width: 52rem; margin: 0 0 1rem; }}
.ms-chips {{ display: flex; flex-wrap: wrap; gap: .45rem; position: relative; z-index: 1; }}
.ms-chip {{ background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.18); border-radius: 999px;
  padding: .22rem .75rem; font-size: .82rem; color: #F1F6F9; }}
.ms-chip-k {{ color: #99F6E4; margin-right: .4rem; font-weight: 600; }}
</style>
<div class="ms-hero">
  <div class="ms-eyebrow">Segmentation d'images médicales</div>
  <div class="ms-title">{html.escape(title)}</div>
  <p class="ms-sub">{html.escape(subtitle)}</p>
  <div class="ms-chips">{chip_html}</div>
</div>"""


FOOTER = """
<div style="margin-top:2.5rem;padding-top:1rem;border-top:1px solid #DCE3E8;font-size:.82rem;color:#5B6B77;
            display:flex;flex-wrap:wrap;gap:.4rem 1.2rem;justify-content:space-between">
  <span><b>MedSeg Studio</b> · mini-projet de l'atelier <i>Applications en imagerie médicale</i>, SUP'COM 2026-2027</span>
  <a href="https://github.com/ramydriwech/medseg-studio" target="_blank" style="color:#0F766E">Code source sur GitHub</a>
</div>"""


TYPE_COLORS = alt.Scale(
    domain=["Classique", "Deep learning", "Référence TP4"],
    range=["#3B6EA8", "#E4572E", "#8E6BBF"],
)
TYPE_LEGEND = "&nbsp;&nbsp;".join(
    f"<span style='color:{c};font-size:1.1em'>■</span> {t}"
    for t, c in zip(TYPE_COLORS.domain, TYPE_COLORS.range)
)


def bar_chart(df: pd.DataFrame, column: str, title: str, fmt: str = ".3f", ascending: bool = False) -> alt.Chart:
    """Horizontal bar chart, one bar per method, sorted best first, value labels at the end.

    The order is computed here and passed explicitly: a ``sort="-x"`` encoding is not kept
    by Vega-Lite once the bars and the labels are layered, which left the bars unsorted.
    """
    data = df.reset_index()[["Méthode", "Type", column]].dropna()
    order = data.sort_values(column, ascending=ascending, kind="stable")["Méthode"].tolist()
    base = alt.Chart(data).encode(
        y=alt.Y("Méthode:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X(f"{column}:Q", title=title),
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        # no per-chart legend (it was clipped in narrow columns): see TYPE_LEGEND above the charts
        color=alt.Color("Type:N", scale=TYPE_COLORS, legend=None),
        tooltip=["Méthode", "Type", alt.Tooltip(f"{column}:Q", format=fmt)],
    )
    labels = base.mark_text(align="left", dx=4, fontSize=11).encode(text=alt.Text(f"{column}:Q", format=fmt))
    return (bars + labels).properties(height=alt.Step(30))


def histogram_chart(hist: dict[str, np.ndarray]) -> alt.Chart:
    colors = {"gris": "#555555", "R": "#E45756", "G": "#54A24B", "B": "#4C78A8"}
    frames = [pd.DataFrame({"Intensité": np.arange(256), "Pixels": h, "Canal": name}) for name, h in hist.items()]
    data = pd.concat(frames)
    return (
        alt.Chart(data)
        .mark_line(strokeWidth=1.4)
        .encode(
            x=alt.X("Intensité:Q", scale=alt.Scale(domain=[0, 255])),
            y=alt.Y("Pixels:Q"),
            color=alt.Color("Canal:N", scale=alt.Scale(domain=list(hist), range=[colors[k] for k in hist]),
                            legend=alt.Legend(orient="top", title=None)),
        )
        .properties(height=220)
    )
