"""Streamlit Web UI for CivicPulse Agreement Auditor with Kamal-inspired selectable themes and red-highlighted PDF viewer."""

from __future__ import annotations

import html
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, TypeVar

import streamlit as st

from civicpulse.auditor import (
    AgreementAuditor,
    HFLoraAnalyzer,
    InLegalBERTAnalyzer,
    OllamaAnalyzer,
    is_ollama_available,
)
from civicpulse.config import DEFAULT_CPU_MODEL_DIR, PROJECT_ROOT
from civicpulse.pdf_highlighter import annotate_pdf_risks, render_pdf_pages_png
from civicpulse.rag.loader import SUPPORTED_EXTENSIONS
from civicpulse.schemas import AuditReport, ChatTurn, ClauseFinding, RiskLevel

st.set_page_config(
    page_title="CivicPulse | Agreement Auditor",
    layout="wide",
    initial_sidebar_state="expanded",
)

_THEMES: dict[str, dict[str, str]] = {
    "Light": {
        "bg": "#ffffff",
        "bg_grad": "radial-gradient(90% 50% at 50% 0%, #f6efe0 0%, #ffffff 60%)",
        "sidebar": "#f5f5f7",
        "card": "#ffffff",
        "panel": "#fffdf5",
        "ink": "#111111",
        "ink_2": "#424242",
        "muted": "#71717a",
        "border": "#111111",
        "shadow": "5px 5px 0 #111111",
        "shadow_hover": "8px 8px 0 #111111",
        "bento": "linear-gradient(155deg, #1b1b1e 0%, #0f0f11 100%)",
        "bento_ink": "#f2f1ec",
        "bento_soft": "rgba(242, 241, 236, 0.68)",
        "conic_a": "#ef5533",
        "conic_b": "#ffc700",
        "conic_c": "#1bc47d",
        "accent": "#ef5533",
        "grid_line": "rgba(17, 17, 17, 0.055)",
        "header_bg": "rgba(255, 255, 255, 0.84)",
        "quote_bg": "#f5f5f7",
        "cta_bg": "#111111",
        "cta_fg": "#ffffff",
    },
    "Dark": {
        "bg": "#0f0f12",
        "bg_grad": "radial-gradient(85% 55% at 50% 0%, #192038 0%, #0f0f12 62%)",
        "sidebar": "#15151a",
        "card": "#18181f",
        "panel": "#1d1e27",
        "ink": "#f2f1ec",
        "ink_2": "rgba(242, 241, 236, 0.78)",
        "muted": "#9294a3",
        "border": "rgba(255, 255, 255, 0.16)",
        "shadow": "0 18px 42px -24px rgba(0, 0, 0, 0.92)",
        "shadow_hover": "0 24px 52px -20px rgba(24, 160, 251, 0.25)",
        "bento": "linear-gradient(155deg, #1b1d29 0%, #111218 100%)",
        "bento_ink": "#f2f1ec",
        "bento_soft": "rgba(242, 241, 236, 0.66)",
        "conic_a": "#18a0fb",
        "conic_b": "#6465ed",
        "conic_c": "#1bc47d",
        "accent": "#18a0fb",
        "grid_line": "rgba(255, 255, 255, 0.04)",
        "header_bg": "rgba(15, 15, 18, 0.82)",
        "quote_bg": "#121218",
        "cta_bg": "#f2f1ec",
        "cta_fg": "#0f0f12",
    },
}


def _build_theme_css(theme_name: str) -> str:
    t = _THEMES.get(theme_name, _THEMES["Light"])
    is_dark = theme_name == "Dark"
    input_bg = "#121218" if is_dark else "#ffffff"
    pill_border = "rgba(255, 255, 255, 0.2)" if is_dark else t["border"]
    return f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter+Tight:wght@500;600;700;800&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

  @property --cp-spin {{
    syntax: "<angle>";
    inherits: false;
    initial-value: 0deg;
  }}

  :root {{
    --cp-bg: {t["bg"]};
    --cp-card: {t["card"]};
    --cp-panel: {t["panel"]};
    --cp-ink: {t["ink"]};
    --cp-ink-2: {t["ink_2"]};
    --cp-muted: {t["muted"]};
    --cp-border: {t["border"]};
    --cp-shadow: {t["shadow"]};
    --cp-shadow-hover: {t["shadow_hover"]};
    --cp-accent: {t["accent"]};
    --cp-bento-ink: {t["bento_ink"]};
    --cp-bento-soft: {t["bento_soft"]};
    --kf-orange: #ef5533;
    --kf-green: #1bc47d;
    --kf-blue: #18a0fb;
    --kf-yellow: #ffc700;
    --kf-display: 'Inter Tight', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    --kf-serif: 'Instrument Serif', Georgia, serif;
    --kf-sans: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    --kf-mono: 'JetBrains Mono', ui-monospace, Menlo, monospace;
    --kf-ease: cubic-bezier(0.22, 1, 0.36, 1);
    --kf-spring: cubic-bezier(0.34, 1.56, 0.64, 1);
  }}

  html, body, .stApp {{
    scroll-behavior: smooth;
    background: {t["bg_grad"]};
    background-color: var(--cp-bg);
    color: var(--cp-ink);
    font-family: var(--kf-sans);
    -webkit-font-smoothing: antialiased;
  }}

  .stApp::before {{
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background-image:
      linear-gradient(to right, {t["grid_line"]} 1px, transparent 1px),
      linear-gradient(to bottom, {t["grid_line"]} 1px, transparent 1px);
    background-size: 56px 56px;
    -webkit-mask-image: linear-gradient(to bottom, #000 26%, transparent 86%);
    mask-image: linear-gradient(to bottom, #000 26%, transparent 86%);
  }}

  [data-testid="stHeader"] {{
    background: transparent !important;
    border-bottom: none !important;
  }}

  [data-testid="stSidebar"] {{
    background: {t["sidebar"]} !important;
    border-right: 1.5px solid {t["border"]};
  }}
  [data-testid="stSidebar"] label,
  [data-testid="stSidebar"] label *,
  [data-testid="stSidebar"] .stMarkdown p,
  [data-testid="stSidebar"] [data-testid="stWidgetLabel"] * {{
    color: var(--cp-ink);
  }}
  [data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
    padding-top: 1.15rem;
  }}

  /* Make native widgets match selected palette cleanly */
  .stSelectbox div[data-baseweb="select"] > div,
  .stTextInput input,
  .stTextArea textarea,
  .stMultiSelect div[data-baseweb="select"] > div {{
    background-color: {input_bg} !important;
    color: var(--cp-ink) !important;
    border: 1.25px solid {t["border"]} !important;
    border-radius: 12px !important;
  }}
  .stRadio label, .stCheckbox label, .stSelectbox label, .stTextInput label, .stExpander summary {{
    color: var(--cp-ink) !important;
  }}
  [data-testid="stFileUploaderDropzone"] {{
    background-color: {input_bg} !important;
    border: 1.5px dashed {t["border"]} !important;
    border-radius: 16px !important;
    color: var(--cp-ink) !important;
  }}
  [data-testid="stFileUploaderDropzoneInstructions"] {{
    display: none !important;
  }}

  .block-container {{
    position: relative;
    z-index: 1;
    max-width: 1200px;
    padding-top: 3.65rem !important;
    padding-bottom: 8.5rem !important;
  }}

  ::-webkit-scrollbar {{ width: 6px; height: 6px; }}
  ::-webkit-scrollbar-track {{ background: transparent; }}
  ::-webkit-scrollbar-thumb {{ background: rgba(128, 128, 128, 0.35); border-radius: 999px; }}
  ::-webkit-scrollbar-thumb:hover {{ background: var(--cp-accent); }}

  /* Pill CTA buttons */
  .stButton > button,
  .stDownloadButton > button,
  [data-testid="stFormSubmitButton"] > button {{
    border-radius: 999px !important;
    font-family: var(--kf-sans);
    font-weight: 600;
    font-size: 0.86rem;
    padding: 0.52rem 1.25rem;
    border: 1.5px solid {pill_border} !important;
    background: {t["cta_bg"]} !important;
    color: {t["cta_fg"]} !important;
    box-shadow: 3px 3px 0 rgba(0, 0, 0, 0.18);
    transition: transform 0.32s var(--kf-spring), background 0.2s ease, box-shadow 0.25s ease;
  }}
  .stButton > button *,
  .stDownloadButton > button *,
  [data-testid="stFormSubmitButton"] > button * {{
    color: {t["cta_fg"]} !important;
  }}
  .stButton > button:hover,
  .stDownloadButton > button:hover,
  [data-testid="stFormSubmitButton"] > button:hover {{
    background: var(--cp-accent) !important;
    color: #ffffff !important;
    transform: translate(-1px, -2px);
    box-shadow: 5px 5px 0 rgba(0, 0, 0, 0.22);
  }}
  .stButton > button:hover *,
  .stDownloadButton > button:hover *,
  [data-testid="stFormSubmitButton"] > button:hover * {{
    color: #ffffff !important;
  }}
  .stButton > button:disabled,
  [data-testid="stFormSubmitButton"] > button:disabled {{
    opacity: 0.38;
    box-shadow: none;
    transform: none;
  }}

  [data-baseweb="tab-list"] {{
    gap: 1.35rem;
    border-bottom: 1px solid {t["border"]};
  }}
  [data-baseweb="tab"] {{
    font-family: var(--kf-mono);
    font-size: 0.76rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--cp-muted) !important;
  }}
  [aria-selected="true"][data-baseweb="tab"] {{
    color: var(--cp-ink) !important;
    font-weight: 600;
  }}

  /* Keyframes */
  @keyframes kfPulse {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(27, 196, 125, 0.5); }}
    65% {{ box-shadow: 0 0 0 8px rgba(27, 196, 125, 0); }}
  }}
  @keyframes cpSpin {{
    to {{ --cp-spin: 360deg; }}
  }}
  @keyframes kfEnter {{
    from {{ opacity: 0; transform: translateY(18px) scale(0.985); }}
    to {{ opacity: 1; transform: none; }}
  }}
  @keyframes kfScrollReveal {{
    from {{ opacity: 0; transform: translateY(24px) scale(0.975); }}
    to {{ opacity: 1; transform: none; }}
  }}
  @keyframes cpGrowX {{
    from {{ transform: scaleX(0); transform-origin: left; }}
    to {{ transform: scaleX(1); transform-origin: left; }}
  }}
  @keyframes cpGrowY {{
    from {{ transform: scaleY(0); transform-origin: bottom; }}
    to {{ transform: scaleY(1); transform-origin: bottom; }}
  }}

  /* Sidebar brand & tiles */
  .cp-sb-brand {{
    background: {t["bento"]};
    color: var(--cp-bento-ink);
    border: 1.5px solid {pill_border};
    border-radius: 18px;
    padding: 1rem 1.05rem;
    margin-bottom: 1rem;
    box-shadow: 4px 4px 0 rgba(0, 0, 0, 0.2);
  }}
  .cp-sb-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.45rem;
  }}
  .cp-sb-name {{
    font-family: var(--kf-display);
    font-weight: 800;
    font-size: 1.25rem;
    letter-spacing: -0.03em;
    color: #ffffff !important;
  }}
  .cp-sb-name em {{
    font-family: var(--kf-serif);
    font-style: italic;
    font-weight: 400;
    color: {t["conic_a"]} !important;
  }}
  .cp-sb-live {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: var(--kf-mono);
    font-size: 0.62rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #36d995 !important;
    background: rgba(27, 196, 125, 0.16);
    border: 1px solid rgba(27, 196, 125, 0.35);
    padding: 0.16rem 0.5rem;
    border-radius: 999px;
  }}
  .cp-sb-sub {{
    font-family: var(--kf-mono);
    font-size: 0.65rem;
    letter-spacing: 0.05em;
    color: var(--cp-bento-soft) !important;
  }}
  .cp-sb-stats {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.55rem;
    margin-top: 0.85rem;
  }}
  .cp-sb-tile {{
    background: var(--cp-card);
    border: 1.5px solid {pill_border};
    border-radius: 14px;
    padding: 0.65rem 0.75rem;
    box-shadow: 3px 3px 0 rgba(0, 0, 0, 0.16);
  }}
  .cp-sb-tile-val {{
    font-family: var(--kf-display);
    font-weight: 800;
    font-size: 1rem;
    color: var(--cp-ink) !important;
    line-height: 1.15;
  }}
  .cp-sb-tile-lbl {{
    font-family: var(--kf-mono);
    font-size: 0.6rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--cp-muted) !important;
    margin-top: 0.2rem;
  }}

  /* Hero */
  .cp-hero {{
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 1rem;
    border-bottom: 1.5px solid {t["border"]};
    padding-bottom: 1.15rem;
    margin-bottom: 1.35rem;
    animation: kfEnter 0.55s var(--kf-ease) both;
  }}
  .cp-brand-head {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-family: var(--kf-display);
    font-size: clamp(1.35rem, 2.1vw, 1.8rem);
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.05;
    color: var(--cp-ink);
    margin: 0 0 0.28rem 0;
  }}
  .cp-brand-head em {{
    font-family: var(--kf-serif);
    font-style: italic;
    font-weight: 400;
    color: var(--cp-accent);
  }}
  .cp-kicker-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--kf-green);
    animation: kfPulse 2.1s ease-out infinite;
  }}
  .cp-title {{
    font-family: var(--kf-display);
    font-size: clamp(2.15rem, 4.1vw, 3.2rem);
    font-weight: 800;
    letter-spacing: -0.04em;
    line-height: 0.98;
    color: var(--cp-ink);
    margin: 0;
  }}
  .cp-title em {{
    font-family: var(--kf-serif);
    font-style: italic;
    font-weight: 400;
    color: var(--cp-accent);
  }}
  .cp-hero-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
  }}
  .cp-hero-badge {{
    font-family: var(--kf-mono);
    font-size: 0.7rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--cp-ink);
    background: var(--cp-panel);
    border: 1.5px solid {pill_border};
    padding: 0.36rem 0.85rem;
    border-radius: 999px;
  }}

  /* Conic glowing Executive Bento (inspired by motion-live .mz-card & .mz-edge) */
  .cp-bento-shell {{
    position: relative;
    border-radius: 25px;
    padding: 2px;
    margin: 0.85rem 0 1.25rem 0;
    background: conic-gradient(from var(--cp-spin), transparent 0deg, {t["conic_a"]} 120deg, {t["conic_b"]} 210deg, {t["conic_c"]} 300deg, transparent 360deg);
    animation: cpSpin 7s linear infinite, kfEnter 0.65s var(--kf-ease) both;
    box-shadow: 0 24px 48px -24px rgba(0, 0, 0, 0.38);
  }}
  .cp-bento-dark {{
    position: relative;
    background: {t["bento"]};
    color: var(--cp-bento-ink);
    border-radius: 23px;
    padding: 1.5rem 1.7rem;
    display: grid;
    grid-template-columns: 1.05fr 1fr;
    gap: 1.6rem;
    align-items: center;
    overflow: hidden;
  }}
  .cp-bento-dark::before {{
    content: "";
    position: absolute;
    inset: 0;
    background-image: radial-gradient(rgba(255, 255, 255, 0.06) 1px, transparent 1.2px);
    background-size: 18px 18px;
    pointer-events: none;
  }}
  @media (max-width: 900px) {{
    .cp-bento-dark {{ grid-template-columns: 1fr; }}
  }}
  .cp-verdict-num {{
    font-family: var(--kf-display);
    font-weight: 800;
    font-size: clamp(2.35rem, 4.2vw, 3.35rem);
    letter-spacing: -0.045em;
    line-height: 0.96;
    margin: 0.35rem 0 0.7rem 0;
  }}
  .cp-bento-chips {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
  }}
  .cp-bento-chip {{
    font-family: var(--kf-mono);
    font-size: 0.68rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 0.28rem 0.65rem;
    border-radius: 999px;
    border: 1px solid rgba(255, 255, 255, 0.18);
    background: rgba(255, 255, 255, 0.07);
    color: var(--cp-bento-ink);
  }}
  .cp-bar-track {{
    height: 12px;
    width: 100%;
    border-radius: 999px;
    overflow: hidden;
    display: flex;
    background: rgba(255, 255, 255, 0.09);
    border: 1px solid rgba(255, 255, 255, 0.14);
    margin: 0.55rem 0 0.65rem 0;
    animation: cpGrowX 0.75s var(--kf-ease) both;
  }}
  .cp-spark-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(46px, 1fr));
    gap: 0.55rem;
    align-items: end;
    height: 86px;
    padding-top: 0.5rem;
  }}
  .cp-spark-col {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.28rem;
    height: 100%;
    justify-content: flex-end;
  }}
  .cp-spark-bar {{
    width: 100%;
    min-height: 6px;
    border-radius: 7px 7px 3px 3px;
    animation: cpGrowY 0.75s var(--kf-ease) both;
  }}
  .cp-spark-lbl {{
    font-family: var(--kf-mono);
    font-size: 0.64rem;
    color: var(--cp-bento-soft);
  }}

  /* Insights Grid */
  .cp-insights-grid {{
    display: grid;
    grid-template-columns: 1.2fr 0.8fr;
    gap: 1.1rem;
    margin-bottom: 1.35rem;
    align-items: stretch;
  }}
  @media (max-width: 960px) {{
    .cp-insights-grid {{ grid-template-columns: 1fr; }}
  }}
  .cp-panel {{
    background: var(--cp-panel);
    border: 1.5px solid {pill_border};
    border-radius: 22px;
    padding: 1.2rem 1.35rem;
    box-shadow: var(--cp-shadow);
    display: flex;
    flex-direction: column;
    gap: 0.75rem;
  }}
  .cp-prio-item {{
    background: var(--cp-card);
    border: 1.25px solid {pill_border};
    border-radius: 14px;
    padding: 0.78rem 0.92rem;
    display: flex;
    flex-direction: column;
    gap: 0.28rem;
  }}
  .cp-cat-row {{ display: flex; flex-direction: column; gap: 0.25rem; }}
  .cp-cat-head {{
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--cp-ink);
  }}
  .cp-cat-meter {{
    height: 8px;
    border-radius: 999px;
    background: rgba(128, 128, 128, 0.16);
    overflow: hidden;
  }}
  .cp-cat-fill {{
    height: 100%;
    border-radius: 999px;
    animation: cpGrowX 0.7s var(--kf-ease) both;
  }}

  .cp-section-head {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 1rem;
    margin: 1.2rem 0 0.8rem 0;
    padding-bottom: 0.45rem;
    border-bottom: 1px solid {t["border"]};
  }}
  .cp-section-title {{
    font-family: var(--kf-display);
    font-size: 1.2rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--cp-ink);
  }}
  .cp-section-meta {{
    font-family: var(--kf-mono);
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--cp-muted);
  }}

  /* Page Triage Cards */
  .cp-page-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
    margin-bottom: 1.3rem;
  }}
  @media (max-width: 960px) {{ .cp-page-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  @media (max-width: 600px) {{ .cp-page-grid {{ grid-template-columns: 1fr; }} }}
  .cp-page-card {{
    background: var(--cp-card);
    border: 1.5px solid {pill_border};
    border-radius: 18px;
    padding: 0.95rem 1.1rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.55rem;
    box-shadow: var(--cp-shadow);
    transition: transform 0.35s var(--kf-spring), box-shadow 0.35s var(--kf-spring);
  }}
  .cp-page-card:hover {{
    transform: translate(-2px, -3px);
    box-shadow: var(--cp-shadow-hover);
  }}

  /* Clause Cards Grid */
  .cp-cards-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1.15rem;
    margin-top: 0.5rem;
    align-items: stretch;
  }}
  @media (max-width: 960px) {{
    .cp-cards-grid {{ grid-template-columns: 1fr; }}
  }}
  .cp-card {{
    position: relative;
    display: flex;
    flex-direction: column;
    gap: 0.65rem;
    background: var(--cp-card);
    border: 1.5px solid {pill_border};
    border-radius: 20px;
    padding: 1.2rem 1.3rem;
    box-shadow: var(--cp-shadow);
    transition: transform 0.38s var(--kf-spring), box-shadow 0.38s var(--kf-spring);
    animation: kfEnter 0.55s var(--kf-ease) both;
  }}
  @supports (animation-timeline: view()) {{
    .cp-page-card, .cp-card {{
      animation: kfScrollReveal linear both;
      animation-timeline: view();
      animation-range: entry 0% entry 24%;
    }}
  }}
  .cp-card:hover {{
    transform: translate(-3px, -4px) rotate(-0.35deg);
    box-shadow: var(--cp-shadow-hover);
  }}

  .cp-card-head {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.75rem;
  }}
  .cp-card-title {{
    font-family: var(--kf-display);
    font-size: 1rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.3;
    color: var(--cp-ink);
  }}
  .cp-card-id {{
    display: inline-block;
    font-family: var(--kf-mono);
    font-size: 0.7rem;
    font-weight: 600;
    color: var(--cp-ink);
    background: {t["quote_bg"]};
    border: 1px solid {pill_border};
    border-radius: 999px;
    padding: 0.1rem 0.52rem;
    margin-right: 0.45rem;
  }}

  .cp-pill {{
    flex-shrink: 0;
    font-family: var(--kf-mono);
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
    border: 1.25px solid {pill_border};
    text-transform: uppercase;
  }}
  .cp-pill-high {{ background: #ffe4dd; color: #b4230e; }}
  .cp-pill-medium {{ background: #fff3c4; color: #8a5b00; }}
  .cp-pill-low {{ background: #fff7d6; color: #7d5b00; }}
  .cp-pill-abstain {{ background: #dff2ff; color: #055c96; }}
  .cp-pill-safe {{ background: #d9fae8; color: #0d6e43; }}

  .cp-score-bar {{
    height: 4px;
    border-radius: 999px;
    background: rgba(128, 128, 128, 0.18);
    overflow: hidden;
  }}
  .cp-score-fill {{
    height: 100%;
    border-radius: 999px;
    animation: cpGrowX 0.7s var(--kf-ease) both;
  }}

  .cp-meta {{
    font-family: var(--kf-mono);
    font-size: 0.7rem;
    letter-spacing: 0.04em;
    color: var(--cp-muted);
  }}
  .cp-quote {{
    font-family: var(--kf-mono);
    font-size: 0.77rem;
    line-height: 1.5;
    color: var(--cp-ink-2);
    padding: 0.65rem 0.85rem;
    border-radius: 12px;
    background: {t["quote_bg"]};
    border: 1px solid {t["border"]};
    max-height: 8.5rem;
    overflow-y: auto;
  }}
  .cp-plain {{
    font-size: 0.88rem;
    line-height: 1.5;
    color: var(--cp-ink-2);
  }}
  .cp-cit {{
    display: inline-block;
    font-family: var(--kf-mono);
    font-size: 0.67rem;
    color: var(--cp-ink);
    padding: 0.18rem 0.55rem;
    margin: 0.15rem 0.3rem 0 0;
    border-radius: 999px;
    border: 1px solid {pill_border};
    background: var(--cp-panel);
  }}
  .cp-redline {{
    margin-top: auto;
    padding: 0.65rem 0.85rem;
    border-radius: 12px;
    border: 1.25px solid #0d6e43;
    background: rgba(27, 196, 125, 0.12);
    font-size: 0.84rem;
    line-height: 1.46;
    color: var(--cp-ink);
  }}
  .cp-disclaimer {{
    margin-top: 1.75rem;
    padding-top: 0.85rem;
    border-top: 1px solid {t["border"]};
    font-size: 0.72rem;
    line-height: 1.5;
    color: var(--cp-muted);
  }}
  .cp-statute-card, .cp-empty-card {{
    background: var(--cp-card);
    border: 1.5px solid {pill_border};
    border-radius: 18px;
    padding: 1.05rem 1.2rem;
    box-shadow: var(--cp-shadow);
    margin-bottom: 0.85rem;
    transition: transform 0.3s var(--kf-spring), box-shadow 0.3s var(--kf-spring);
  }}
  .cp-statute-card:hover, .cp-empty-card:hover {{
    transform: translate(-2px, -3px);
    box-shadow: var(--cp-shadow-hover);
  }}
  .cp-empty-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
    margin-top: 1.15rem;
  }}
  @media (max-width: 900px) {{
    .cp-empty-grid {{ grid-template-columns: 1fr; }}
  }}
  .cp-pdf-frame {{
    background: var(--cp-card);
    border: 1.5px solid {pill_border};
    border-radius: 18px;
    padding: 0.75rem;
    box-shadow: var(--cp-shadow);
  }}
  .st-key-sys_monitor_dock {{
    position: fixed !important;
    right: 20px !important;
    bottom: 18px !important;
    z-index: 999 !important;
    width: auto !important;
    min-width: 150px;
    max-width: 315px;
    background: var(--cp-card);
    border: 1.5px solid var(--cp-border);
    border-radius: 16px;
    padding: 0.55rem 0.85rem;
    box-shadow: var(--cp-shadow);
  }}
  .st-key-law_chat_panel {{
    position: fixed !important;
    bottom: 16px !important;
    left: 50% !important;
    transform: translateX(-50%) !important;
    z-index: 1005 !important;
    width: min(620px, calc(100vw - 260px)) !important;
    background: var(--cp-card);
    border: 1.5px solid var(--cp-border);
    border-radius: 20px;
    padding: 0.65rem 0.9rem;
    box-shadow: var(--cp-shadow-hover);
  }}
  @media (min-width: 769px) {{
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="true"]) .st-key-law_chat_panel {{
      left: calc(50% + 140px) !important;
      width: min(600px, calc(100vw - 560px)) !important;
    }}
  }}
  @media (max-width: 768px) {{
    .st-key-law_chat_panel {{
      width: calc(100vw - 28px) !important;
      left: 50% !important;
    }}
  }}
  .cp-chat-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 0.35rem;
    margin-bottom: 0.35rem;
    border-bottom: 1px solid {pill_border};
  }}
  .cp-chat-title {{
    font-family: "Instrument Serif", Georgia, serif;
    font-size: 1.2rem;
    color: var(--cp-ink);
    line-height: 1.1;
  }}
  .cp-chat-engine {{
    font-family: "JetBrains Mono", monospace;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.16rem 0.5rem;
    border-radius: 999px;
    border: 1px solid {pill_border};
    background: var(--cp-panel);
    color: var(--cp-ink);
  }}
  .cp-sys-panel {{
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
    margin-bottom: 0.35rem;
  }}
  .cp-sys-head {{
    font-family: "JetBrains Mono", monospace;
    font-size: 0.67rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--cp-muted);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .cp-sys-row {{
    display: flex;
    flex-direction: column;
    gap: 0.22rem;
  }}
  .cp-sys-label {{
    display: flex;
    justify-content: space-between;
    font-family: "JetBrains Mono", monospace;
    font-size: 0.73rem;
    font-weight: 600;
    color: var(--cp-ink);
  }}
  .cp-sys-sub {{
    font-family: "JetBrains Mono", monospace;
    font-size: 0.67rem;
    color: var(--cp-muted);
  }}
  .cp-sys-bar {{
    height: 7px;
    width: 100%;
    border-radius: 999px;
    background: var(--cp-panel);
    border: 1px solid {pill_border};
    overflow: hidden;
  }}
  .cp-sys-fill {{
    height: 100%;
    border-radius: 999px;
    transition: width 0.35s ease;
  }}

  @media (prefers-reduced-motion: reduce) {{
    html, body, .stApp {{ scroll-behavior: auto; }}
    .cp-hero, .cp-bento-shell, .cp-page-card, .cp-card, .cp-kicker-dot, .cp-bar-track, .cp-spark-bar {{
      animation: none !important;
      transition: none !important;
      transform: none !important;
    }}
  }}
</style>
"""


@st.cache_resource
def load_auditor(
    backend_mode: str,
    adapter_path: str | None,
    fast_hybrid: bool = True,
    ollama_model: str = "civicpulse-qwen",
) -> AgreementAuditor:
    local_chat_llm: OllamaAnalyzer | None = None
    if is_ollama_available(model_name="qwen2.5:3b"):
        local_chat_llm = OllamaAnalyzer(model_name="qwen2.5:3b", fast_hybrid=False)
    elif is_ollama_available(model_name="civicpulse-qwen"):
        local_chat_llm = OllamaAnalyzer(model_name="civicpulse-qwen", fast_hybrid=False)

    if backend_mode == "CivicPulse-Qwen (Ollama Quantized)":
        return AgreementAuditor(analyzer=OllamaAnalyzer(model_name=ollama_model, fast_hybrid=fast_hybrid))
    if backend_mode == "Qwen2.5-3B LoRA Adapter (Colab / Kaggle)" and adapter_path:
        return AgreementAuditor(analyzer=HFLoraAnalyzer(adapter_path, fast_hybrid=fast_hybrid))
    if backend_mode == "Fine-Tuned InLegalBERT (Local CPU)" and DEFAULT_CPU_MODEL_DIR.exists():
        return AgreementAuditor(analyzer=InLegalBERTAnalyzer(DEFAULT_CPU_MODEL_DIR), chat_analyzer=local_chat_llm)
    return AgreementAuditor(chat_analyzer=local_chat_llm)


@st.cache_data(show_spinner=False)
def _cached_annotated_pdf(
    pdf_bytes: bytes,
    findings_json: str,
) -> tuple[bytes, list[bytes], dict[int, int]]:
    from pydantic import TypeAdapter

    findings = TypeAdapter(list[ClauseFinding]).validate_json(findings_json)
    annotated_bytes, hits = annotate_pdf_risks(pdf_bytes, findings)
    page_pngs = render_pdf_pages_png(annotated_bytes, dpi=145)
    return annotated_bytes, page_pngs, hits


def _format_html_multiline(text: str) -> str:
    """Escape text for HTML and convert newlines to <br> so CommonMark never splits HTML cards."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return html.escape(normalized).replace("\n", "<br>")


def _risk_color(level: RiskLevel) -> str:
    return {
        RiskLevel.HIGH: "#ef5533",
        RiskLevel.MEDIUM: "#ffc700",
        RiskLevel.LOW: "#ffc700",
        RiskLevel.ABSTAIN: "#18a0fb",
        RiskLevel.SAFE: "#1bc47d",
    }[level]


def _categorize_finding(finding: ClauseFinding) -> str:
    if finding.risk_level == RiskLevel.SAFE:
        return "Routine & Safe"
    if finding.risk_level == RiskLevel.ABSTAIN:
        return "Unverified / State Law"
    blob = f"{finding.issue_summary} {finding.clause_quote}".lower()
    if any(k in blob for k in ("fee", "rent", "deposit", "payment", "wage", "salary", "holdover", "penalty", "bond")):
        return "Financial & Fee Traps"
    if any(k in blob for k in ("indemnif", "negligence", "misconduct", "repair", "structural", "waive")):
        return "Liability & Repairs"
    if any(k in blob for k in ("evict", "utility", "lock", "entry", "privacy", "terminat")):
        return "Eviction, Entry & Exit"
    if any(k in blob for k in ("arbitrat", "court", "renew", "non-compete", "ip", "data", "register")):
        return "Lock-In, Disputes & IP"
    return "Contractual Risk"


def _build_finding_card_html(finding: ClauseFinding) -> str:
    """Build single-line CommonMark-safe HTML for one audited ClauseFinding card."""
    lvl = finding.risk_level.value.lower()
    pill_label = {
        RiskLevel.HIGH: "HIGH RISK",
        RiskLevel.MEDIUM: "MEDIUM RISK",
        RiskLevel.LOW: "LOW RISK",
        RiskLevel.ABSTAIN: "ABSTAIN",
        RiskLevel.SAFE: "SAFE",
    }[finding.risk_level]

    parts: list[str] = [
        f'<div class="cp-card cp-card-{lvl}">',
        '<div class="cp-card-head">',
        f'<div class="cp-card-title"><span class="cp-card-id">{html.escape(finding.clause_id)}</span>{html.escape(finding.issue_summary)}</div>',
        f'<span class="cp-pill cp-pill-{lvl}">{pill_label}</span>',
        "</div>",
    ]

    bar_pct = int(max(4, min(100, round(finding.risk_score * 100))))
    bar_color = _risk_color(finding.risk_level)
    parts.append(
        f'<div class="cp-score-bar"><div class="cp-score-fill" style="width:{bar_pct}%;background:{bar_color};"></div></div>'
    )

    page_tag = f"Page {finding.page_number} · " if finding.page_number else ""
    parts.append(
        f'<div class="cp-meta">{html.escape(page_tag)}Score {finding.risk_score:.2f} · {html.escape(finding.risk_source.title())}</div>'
    )
    parts.append(f'<div class="cp-quote">{_format_html_multiline(finding.clause_quote)}</div>')
    parts.append(f'<div class="cp-plain">{_format_html_multiline(finding.plain_english)}</div>')

    if finding.citations:
        chips = "".join(
            f'<span class="cp-cit">{html.escape(cit.act)} | Sec. {html.escape(cit.section)} '
            f'[{"VERIFIED" if cit.verified else "REJECTED"}]</span>'
            for cit in finding.citations
        )
        parts.append(f"<div>{chips}</div>")

    if finding.abstention_reason:
        parts.append(
            f'<div class="cp-plain"><strong>Abstention:</strong> {_format_html_multiline(finding.abstention_reason)}</div>'
        )

    if finding.suggested_redline:
        parts.append(
            f'<div class="cp-redline"><strong>Counter-Proposal:</strong> '
            f"{_format_html_multiline(finding.suggested_redline)}</div>"
        )

    parts.append("</div>")
    return "".join(parts)


def _format_markdown_brief(report: AuditReport) -> str:
    lines = [
        f"# CivicPulse Legal Audit Brief ({report.overall_risk.value})",
        "",
        f"- **Domain**: {report.agreement_domain.title()}",
        f"- **Jurisdiction**: {report.active_jurisdiction or report.detected_state or 'Central'}",
        f"- **Citation Validity**: {report.citation_validity_rate:.0%}",
        f"- **Quote Grounding**: {report.quote_grounding_rate:.0%}",
        "",
        "## Flagged Findings",
        "",
    ]
    flagged = [f for f in report.findings if f.risk_level != RiskLevel.SAFE]
    for f in flagged:
        lines.append(f"### {f.clause_id} [{f.risk_level.value} · {f.risk_score:.2f}] — {f.issue_summary}")
        lines.append(f"> {f.clause_quote}")
        lines.append(f"- **Analysis**: {f.plain_english}")
        if f.suggested_redline:
            lines.append(f"- **Redline**: {f.suggested_redline}")
        lines.append("")
    if not flagged:
        lines.append("No high-risk or abstention flags detected.")
    return "\n".join(lines)


def _build_executive_bento_html(report: AuditReport) -> str:
    total = max(1, len(report.findings))
    counts = {lvl: sum(1 for f in report.findings if f.risk_level == lvl) for lvl in RiskLevel}
    peak_score = max((f.risk_score for f in report.findings), default=0.0)
    jur_label = report.active_jurisdiction or (report.detected_state or "Central / Unspecified").title()
    verdict_color = _risk_color(report.overall_risk)

    segments = []
    for lvl in (RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.LOW, RiskLevel.ABSTAIN, RiskLevel.SAFE):
        cnt = counts[lvl]
        if cnt:
            pct = (cnt / total) * 100
            segments.append(
                f'<div style="width:{pct:.2f}%;background:{_risk_color(lvl)};" title="{lvl.value}: {cnt}"></div>'
            )

    if report.page_summaries:
        spark_cols = []
        for ps in report.page_summaries:
            h_pct = max(10, int(round(ps.max_risk_score * 100)))
            color = _risk_color(ps.overall_risk)
            spark_cols.append(
                f'<div class="cp-spark-col">'
                f'<span class="cp-spark-lbl">{ps.max_risk_score:.2f}</span>'
                f'<div class="cp-spark-bar" style="height:{h_pct}%;background:{color};"></div>'
                f'<span class="cp-spark-lbl">P{ps.page_number}</span>'
                f"</div>"
            )
        right_viz = (
            '<div style="font-family:var(--kf-mono);font-size:0.68rem;text-transform:uppercase;letter-spacing:0.08em;color:var(--cp-bento-soft);margin-top:0.75rem;">'
            "Page Risk Profile"
            "</div>"
            f'<div class="cp-spark-grid">{"".join(spark_cols)}</div>'
        )
    else:
        right_viz = ""

    return "".join([
        '<div class="cp-bento-shell">',
        '<div class="cp-bento-dark">',
        '<div style="position:relative;z-index:1;">',
        '<div style="font-family:var(--kf-mono);font-size:0.7rem;letter-spacing:0.08em;text-transform:uppercase;color:var(--cp-bento-soft);">Executive Verdict</div>',
        f'<div class="cp-verdict-num" style="color:{verdict_color};">{html.escape(report.overall_risk.value)} · {int(round(peak_score * 100))}%</div>',
        '<div class="cp-bento-chips">',
        f'<span class="cp-bento-chip">{html.escape(report.agreement_domain.title())}</span>',
        f'<span class="cp-bento-chip">{html.escape(jur_label)}</span>',
        f'<span class="cp-bento-chip">{len(report.findings)} Clauses</span>',
        f'<span class="cp-bento-chip">{report.citation_validity_rate:.0%} Citations</span>',
        "</div>",
        "</div>",
        '<div style="position:relative;z-index:1;">',
        '<div style="display:flex;justify-content:space-between;font-family:var(--kf-mono);font-size:0.68rem;text-transform:uppercase;letter-spacing:0.06em;color:var(--cp-bento-soft);">'
        f'<span>Distribution</span><span>{counts[RiskLevel.HIGH]} High · {counts[RiskLevel.ABSTAIN]} Abstain · {counts[RiskLevel.SAFE]} Safe</span>'
        "</div>",
        f'<div class="cp-bar-track">{"".join(segments)}</div>',
        right_viz,
        "</div>",
        "</div>",
        "</div>",
    ])


def _build_insights_row_html(report: AuditReport) -> str:
    flagged = sorted(
        [f for f in report.findings if f.risk_level in (RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.ABSTAIN)],
        key=lambda f: f.risk_score,
        reverse=True,
    )
    if flagged:
        prio_cards = []
        for f in flagged[:3]:
            action = f.suggested_redline or f.abstention_reason or f.plain_english
            prio_cards.append(
                f'<div class="cp-prio-item">'
                f'<div class="cp-card-head">'
                f'<span class="cp-card-title" style="font-size:0.9rem;"><span class="cp-card-id">{html.escape(f.clause_id)}</span>{html.escape(f.issue_summary)}</span>'
                f'<span class="cp-pill cp-pill-{f.risk_level.value.lower()}">{f.risk_score:.2f}</span>'
                f"</div>"
                f'<div class="cp-plain" style="font-size:0.8rem;">{html.escape(action)}</div>'
                f"</div>"
            )
        prio_body = "".join(prio_cards)
    else:
        prio_body = '<div class="cp-prio-item"><div class="cp-plain">No high-risk clauses require renegotiation.</div></div>'

    cat_counts: dict[str, int] = {}
    for f in report.findings:
        cat = _categorize_finding(f)
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
    total = max(1, len(report.findings))
    cat_palette = {
        "Financial & Fee Traps": "#ef5533",
        "Liability & Repairs": "#ff7a5c",
        "Eviction, Entry & Exit": "#d946ef",
        "Lock-In, Disputes & IP": "#ffc700",
        "Unverified / State Law": "#18a0fb",
        "Contractual Risk": "#6465ed",
        "Routine & Safe": "#1bc47d",
    }
    cat_rows = []
    for cat, cnt in sorted(cat_counts.items(), key=lambda kv: kv[1], reverse=True):
        pct = int(round((cnt / total) * 100))
        color = cat_palette.get(cat, "#111111")
        cat_rows.append(
            f'<div class="cp-cat-row">'
            f'<div class="cp-cat-head"><span>{html.escape(cat)}</span><span class="cp-meta">{cnt} ({pct}%)</span></div>'
            f'<div class="cp-cat-meter"><div class="cp-cat-fill" style="width:{max(6, pct)}%;background:{color};"></div></div>'
            f"</div>"
        )

    return "".join([
        '<div class="cp-insights-grid">',
        '<div class="cp-panel">',
        '<div style="display:flex;justify-content:space-between;align-items:center;">'
        '<span class="cp-section-title" style="font-size:1.05rem;">Top Negotiation Priorities</span>'
        '<span class="cp-section-meta">Ranked Impact</span>'
        "</div>",
        prio_body,
        "</div>",
        '<div class="cp-panel">',
        '<div style="display:flex;justify-content:space-between;align-items:center;">'
        '<span class="cp-section-title" style="font-size:1.05rem;">Risk Taxonomy</span>'
        f'<span class="cp-section-meta">{len(report.findings)} Total</span>'
        "</div>",
        "".join(cat_rows),
        "</div>",
        "</div>",
    ])


def _render_highlighted_pdf_tab(report: AuditReport, pdf_bytes: bytes) -> None:
    from pydantic import TypeAdapter

    findings_json = TypeAdapter(list[ClauseFinding]).dump_json(report.findings).decode("utf-8")
    annotated_bytes, page_pngs, hits_map = _cached_annotated_pdf(pdf_bytes, findings_json)

    c_info, c_filter, c_dl = st.columns([2, 2, 1.4], vertical_alignment="center")
    with c_info:
        total_marks = sum(hits_map.values())
        st.markdown(
            f'<div class="cp-meta">Red Highlights: {total_marks} regions across {len(page_pngs)} pages</div>',
            unsafe_allow_html=True,
        )
    with c_filter:
        view_mode = st.radio(
            "Pages",
            ["Flagged Pages Only", "All Pages"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with c_dl:
        st.download_button(
            "Download Highlighted PDF",
            data=annotated_bytes,
            file_name="civicpulse_highlighted.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    flagged_by_page: dict[int, list[ClauseFinding]] = {}
    for f in report.findings:
        if f.risk_level in (RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.LOW, RiskLevel.ABSTAIN):
            pno = f.page_number or 1
            flagged_by_page.setdefault(pno, []).append(f)

    pages_to_show = [
        idx + 1
        for idx in range(len(page_pngs))
        if view_mode == "All Pages" or (idx + 1) in flagged_by_page
    ]
    if not pages_to_show:
        pages_to_show = list(range(1, len(page_pngs) + 1))

    for pno in pages_to_show:
        p_flags = sorted(flagged_by_page.get(pno, []), key=lambda x: x.risk_score, reverse=True)
        st.markdown(
            f'<div class="cp-section-head"><span class="cp-section-title">Page {pno}</span>'
            f'<span class="cp-section-meta">{len(p_flags)} Flagged · {hits_map.get(pno, 0)} Highlights</span></div>',
            unsafe_allow_html=True,
        )
        col_pdf, col_notes = st.columns([7, 5], gap="large")
        with col_pdf:
            st.markdown('<div class="cp-pdf-frame">', unsafe_allow_html=True)
            st.image(page_pngs[pno - 1], use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with col_notes:
            if p_flags:
                cards = "".join(_build_finding_card_html(f) for f in p_flags)
                st.markdown(f'<div style="display:flex;flex-direction:column;gap:0.9rem;">{cards}</div>', unsafe_allow_html=True)
            else:
                st.markdown(
                    '<div class="cp-panel"><div class="cp-card-title">Clean Page</div>'
                    '<div class="cp-plain">No high-risk clauses flagged on this page.</div></div>',
                    unsafe_allow_html=True,
                )


def _render_report(report: AuditReport) -> None:
    st.markdown(_build_executive_bento_html(report), unsafe_allow_html=True)

    if not report.is_relevant_agreement:
        st.warning(report.relevance_reason or "Not recognized as a contractual agreement.")
        return

    for warn in report.jurisdiction_warnings:
        st.warning(warn)

    flagged_findings = sorted(
        [f for f in report.findings if f.risk_level in (RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.ABSTAIN)],
        key=lambda f: f.risk_score,
        reverse=True,
    )

    pdf_bytes: bytes | None = st.session_state.get("uploaded_pdf_bytes")
    has_pdf = bool(pdf_bytes)

    tab_labels = [f"Priority Traps ({len(flagged_findings)})"]
    if has_pdf:
        tab_labels.append("Highlighted PDF")
    tab_labels.extend([
        f"Taxonomy & Pages ({len(report.page_summaries)})" if report.page_summaries else "Risk Taxonomy",
        f"All Clauses ({len(report.findings)})",
    ])
    tabs = st.tabs(tab_labels)
    tab_idx = 0

    with tabs[tab_idx]:
        if flagged_findings:
            cards_html = "".join(_build_finding_card_html(finding) for finding in flagged_findings)
            st.markdown(f'<div class="cp-cards-grid">{cards_html}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="cp-panel"><div class="cp-card-title">No High-Risk Traps Detected</div>'
                '<div class="cp-plain">All audited clauses passed rule, statutory, and boilerplate checks.</div></div>',
                unsafe_allow_html=True,
            )
    tab_idx += 1

    if has_pdf and pdf_bytes is not None:
        with tabs[tab_idx]:
            _render_highlighted_pdf_tab(report, pdf_bytes)
        tab_idx += 1

    with tabs[tab_idx]:
        st.markdown(_build_insights_row_html(report), unsafe_allow_html=True)
        if report.page_summaries:
            page_cards = []
            for ps in report.page_summaries:
                lvl = ps.overall_risk.value.lower()
                triggers = ", ".join(ps.top_trigger_clause_ids) or "None"
                page_cards.append(
                    f'<div class="cp-page-card">'
                    f'<div class="cp-card-head">'
                    f'<span class="cp-card-title">Page {ps.page_number}</span>'
                    f'<span class="cp-pill cp-pill-{lvl}">{html.escape(ps.overall_risk.value)}</span>'
                    f"</div>"
                    f'<div class="cp-meta">Peak {ps.max_risk_score:.2f} · Triggers: {html.escape(triggers)}</div>'
                    f"</div>"
                )
            st.markdown(
                f'<div class="cp-section-head"><span class="cp-section-title">Page Breakdown</span>'
                f'<span class="cp-section-meta">{len(report.page_summaries)} Pages</span></div>'
                f'<div class="cp-page-grid">{"".join(page_cards)}</div>',
                unsafe_allow_html=True,
            )
    tab_idx += 1

    with tabs[tab_idx]:
        col_title, col_filter = st.columns([2, 3], vertical_alignment="bottom")
        with col_filter:
            risk_filter = st.multiselect(
                "Filter Risk",
                ["HIGH", "MEDIUM", "LOW", "ABSTAIN", "SAFE"],
                default=["HIGH", "MEDIUM", "LOW", "ABSTAIN", "SAFE"],
                label_visibility="collapsed",
            )
        visible_findings = [
            finding for finding in report.findings if finding.risk_level.value in risk_filter
        ]
        count_label = (
            f"{len(visible_findings)} Clauses"
            if len(visible_findings) == len(report.findings)
            else f"{len(visible_findings)} of {len(report.findings)} Clauses"
        )
        with col_title:
            st.markdown(
                f'<div class="cp-section-head" style="margin:0;border:none;padding:0;">'
                f'<span class="cp-section-title">Full Clause Audit</span>'
                f'<span class="cp-section-meta">{count_label}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
        if visible_findings:
            ordered = sorted(
                visible_findings,
                key=lambda f: (0 if f.risk_level in (RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.ABSTAIN) else 1),
            )
            all_html = "".join(_build_finding_card_html(finding) for finding in ordered)
            st.markdown(f'<div class="cp-cards-grid">{all_html}</div>', unsafe_allow_html=True)

    dl1, dl2, _ = st.columns([1, 1, 3])
    with dl1:
        st.download_button(
            "Export Brief (.md)",
            data=_format_markdown_brief(report),
            file_name="civicpulse_audit_brief.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Export JSON",
            data=report.model_dump_json(indent=2),
            file_name="civicpulse_audit_report.json",
            mime="application/json",
            use_container_width=True,
        )

    st.markdown(f'<div class="cp-disclaimer">{html.escape(report.disclaimer)}</div>', unsafe_allow_html=True)


def _collect_system_telemetry(analyzer: object | None = None) -> dict[str, object]:
    """Collect live CPU, RAM, GPU utilization, VRAM, and active inference device."""
    cpu_pct: float | None = None
    ram_used_gb: float | None = None
    ram_total_gb: float | None = None
    ram_pct: float | None = None

    try:
        import psutil

        cpu_pct = float(psutil.cpu_percent(interval=0.08))
        vm = psutil.virtual_memory()
        ram_used_gb = vm.used / (1024**3)
        ram_total_gb = vm.total / (1024**3)
        ram_pct = float(vm.percent)
    except Exception:
        pass

    gpu_name = "CPU Only (No CUDA)"
    gpu_util_pct: float | None = None
    vram_used_gb: float | None = None
    vram_total_gb: float | None = None
    cuda_active = False

    try:
        import torch

        cuda_active = bool(torch.cuda.is_available())
        if cuda_active:
            gpu_name = str(torch.cuda.get_device_name(0))
            free_b, total_b = torch.cuda.mem_get_info(0)
            vram_total_gb = total_b / (1024**3)
            vram_used_gb = (total_b - free_b) / (1024**3)
    except Exception:
        pass

    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            proc = subprocess.run(
                [
                    smi,
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 4:
                    gpu_name = parts[0] or gpu_name
                    gpu_util_pct = float(parts[1])
                    vram_used_gb = float(parts[2]) / 1024.0
                    vram_total_gb = float(parts[3]) / 1024.0
                    cuda_active = True
        except Exception:
            pass

    engine_name = type(analyzer).__name__ if analyzer is not None else "RuleAssistedAnalyzer"
    if engine_name == "HFLoraAnalyzer":
        model_loaded = getattr(analyzer, "model", None) is not None
        if cuda_active:
            pipeline_note = (
                "Parse/RAG: CPU | Qwen2.5-3B: GPU (Loaded)"
                if model_loaded
                else "Parse/RAG: CPU | Qwen2.5-3B: GPU (Lazy)"
            )
        else:
            pipeline_note = "Parse/RAG/Qwen: CPU"
    elif engine_name == "OllamaAnalyzer":
        pipeline_note = "Parse/RAG: CPU | Qwen: Ollama"
    else:
        pipeline_note = f"Parse/RAG/{engine_name.replace('Analyzer', '')}: CPU"

    return {
        "cpu_pct": cpu_pct,
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
        "ram_pct": ram_pct,
        "cuda_active": cuda_active,
        "gpu_name": gpu_name,
        "gpu_util_pct": gpu_util_pct,
        "vram_used_gb": vram_used_gb,
        "vram_total_gb": vram_total_gb,
        "pipeline_note": pipeline_note,
    }


def _build_telemetry_html(stats: dict[str, object], status_badge: str = "LIVE") -> str:
    """Render compact Neo-Brutalist CPU/RAM/GPU telemetry HTML without blank lines."""
    cpu_pct = stats.get("cpu_pct")
    ram_pct = stats.get("ram_pct")
    ram_used = stats.get("ram_used_gb")
    ram_total = stats.get("ram_total_gb")
    gpu_name = str(stats.get("gpu_name") or "CPU Only")
    gpu_util = stats.get("gpu_util_pct")
    vram_used = stats.get("vram_used_gb")
    vram_total = stats.get("vram_total_gb")
    pipeline_note = str(stats.get("pipeline_note") or "")

    cpu_label = f"{cpu_pct:.0f}%" if isinstance(cpu_pct, (int, float)) else "N/A"
    cpu_w = min(100.0, max(0.0, float(cpu_pct))) if isinstance(cpu_pct, (int, float)) else 0.0
    ram_text = (
        f"{ram_used:.1f} / {ram_total:.1f} GB ({ram_pct:.0f}%)"
        if isinstance(ram_used, (int, float)) and isinstance(ram_total, (int, float)) and isinstance(ram_pct, (int, float))
        else "N/A"
    )

    if isinstance(vram_used, (int, float)) and isinstance(vram_total, (int, float)) and vram_total > 0:
        vram_pct = min(100.0, max(0.0, (vram_used / vram_total) * 100.0))
        vram_label = f"{vram_used:.1f} / {vram_total:.1f} GB"
        gpu_bar_w = min(100.0, max(0.0, float(gpu_util))) if isinstance(gpu_util, (int, float)) else vram_pct
        gpu_pct_str = f"{gpu_util:.0f}% util" if isinstance(gpu_util, (int, float)) else f"{vram_pct:.0f}% VRAM"
    else:
        vram_label = "No CUDA GPU"
        gpu_bar_w = 0.0
        gpu_pct_str = "Inactive"

    return (
        '<div class="cp-sys-panel">'
        f'<div class="cp-sys-head"><span>Compute Monitor</span><span>{html.escape(status_badge)}</span></div>'
        '<div class="cp-sys-row">'
        f'<div class="cp-sys-label"><span>CPU</span><span>{html.escape(cpu_label)}</span></div>'
        f'<div class="cp-sys-bar"><div class="cp-sys-fill" style="width:{cpu_w:.1f}%;background:#ef5533;"></div></div>'
        f'<div class="cp-sys-sub">RAM: {html.escape(ram_text)}</div>'
        '</div>'
        '<div class="cp-sys-row">'
        f'<div class="cp-sys-label"><span>GPU</span><span>{html.escape(gpu_pct_str)}</span></div>'
        f'<div class="cp-sys-bar"><div class="cp-sys-fill" style="width:{gpu_bar_w:.1f}%;background:#0d9488;"></div></div>'
        f'<div class="cp-sys-sub">{html.escape(gpu_name)} | VRAM: {html.escape(vram_label)}</div>'
        '</div>'
        f'<div class="cp-sys-sub">{html.escape(pipeline_note)}</div>'
        '</div>'
    )


_T = TypeVar("_T")


def _run_audit_with_live_telemetry(
    analyzer: object | None,
    fn: Callable[[], _T],
    telemetry_slot: object | None = None,
    show_telemetry: bool = False,
) -> _T:
    """Run an audit in a worker thread while streaming live CPU/GPU stats into telemetry_slot."""
    outcome: dict[str, object] = {}

    def _worker() -> None:
        try:
            outcome["result"] = fn()
        except BaseException as exc:  # pragma: no cover - propagated on main thread
            outcome["error"] = exc

    worker = threading.Thread(target=_worker, daemon=True)
    started = time.monotonic()
    worker.start()

    while worker.is_alive():
        if show_telemetry and telemetry_slot is not None:
            elapsed = time.monotonic() - started
            stats = _collect_system_telemetry(analyzer)
            telemetry_slot.markdown(
                _build_telemetry_html(stats, status_badge=f"AUDITING {elapsed:.0f}s"),
                unsafe_allow_html=True,
            )
        worker.join(timeout=0.55)

    if "error" in outcome:
        raise outcome["error"]  # type: ignore[misc]
    return outcome["result"]  # type: ignore[return-value]


@st.fragment(run_every=2)
def _render_idle_telemetry_fragment(analyzer: object | None) -> None:
    """Auto-refresh live CPU and GPU usage every 2 seconds while idle."""
    stats = _collect_system_telemetry(analyzer)
    st.markdown(_build_telemetry_html(stats, status_badge="LIVE"), unsafe_allow_html=True)


def main() -> None:
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = False
    if "show_law_chat" not in st.session_state:
        st.session_state["show_law_chat"] = False
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    selected_theme = "Dark" if st.session_state["dark_mode"] else "Light"

    dock = st.container(key="sys_monitor_dock")
    with dock:
        idle_dock_slot = st.container()
        telemetry_live_slot = st.empty()
        show_sys = st.toggle("CPU / GPU", key="show_sys_monitor")

    with st.sidebar:
        cpu_trained = DEFAULT_CPU_MODEL_DIR.exists()
        ollama_ready = is_ollama_available(model_name="civicpulse-qwen")
        default_lora = Path(PROJECT_ROOT) / "qwen25-3b-indian-legal-dpo"
        backend_choices: list[str] = []
        if cpu_trained:
            backend_choices.append("Fine-Tuned InLegalBERT (Local CPU)")
        if ollama_ready:
            backend_choices.append("CivicPulse-Qwen (Ollama Quantized)")
        if default_lora.exists():
            backend_choices.extend(
                [
                    "Qwen2.5-3B LoRA Adapter (Colab / Kaggle)",
                    "RuleAssistedAnalyzer (Baseline)",
                ]
            )
        else:
            backend_choices.extend(
                [
                    "RuleAssistedAnalyzer (Baseline)",
                    "Qwen2.5-3B LoRA Adapter (Colab / Kaggle)",
                ]
            )

        st.markdown(
            """
            <div class="cp-sb-brand">
              <div class="cp-sb-top">
                <div class="cp-sb-name">Civic<em>Pulse</em></div>
                <span class="cp-sb-live"><span class="cp-kicker-dot" style="width:6px;height:6px;"></span>Live</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        backend_mode = st.selectbox("Model Backend", backend_choices)
        c_dom, c_st = st.columns(2)
        with c_dom:
            domain_opt = st.selectbox("Domain", ["auto", "rental", "employment"])
        with c_st:
            state_opt = st.text_input("State", placeholder="Auto / MH / UP")
        adapter_path = ""
        ollama_model = "civicpulse-qwen"
        fast_hybrid = True
        if backend_mode == "CivicPulse-Qwen (Ollama Quantized)":
            ollama_model = st.text_input("Ollama Tag", value="civicpulse-qwen")
            fast_hybrid = st.checkbox("Fast Hybrid Cascade", value=True)
        elif backend_mode == "Qwen2.5-3B LoRA Adapter (Colab / Kaggle)":
            adapter_path = st.text_input(
                "LoRA Adapter Path",
                value="./qwen25-3b-indian-legal-dpo" if default_lora.exists() else "",
                placeholder="./qwen25-3b-indian-legal-dpo",
            )
            fast_hybrid = st.checkbox("Fast Hybrid Cascade", value=True)
        auditor = load_auditor(
            backend_mode,
            adapter_path.strip() or None,
            fast_hybrid=fast_hybrid,
            ollama_model=ollama_model.strip() or "civicpulse-qwen",
        )
        engine_short = type(auditor.analyzer).__name__.replace("Analyzer", "")
        st.markdown(
            f'<div class="cp-sb-stats">'
            f'<div class="cp-sb-tile"><div class="cp-sb-tile-val">{len(auditor.statutes)}</div><div class="cp-sb-tile-lbl">Statutes</div></div>'
            f'<div class="cp-sb-tile"><div class="cp-sb-tile-val">{html.escape(engine_short)}</div><div class="cp-sb-tile-lbl">Engine</div></div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.session_state.get("last_report") is not None:
            st.write("")
            if st.button("New Audit", use_container_width=True):
                st.session_state["last_report"] = None
                st.session_state["uploaded_pdf_bytes"] = None
                st.session_state["chat_history"] = []
                st.rerun()

    col_hero, col_mode = st.columns([6, 1.1], vertical_alignment="top")
    with col_mode:
        is_dark = st.toggle("Dark", key="dark_mode")
    selected_theme = "Dark" if is_dark else "Light"

    st.markdown(_build_theme_css(selected_theme), unsafe_allow_html=True)

    with col_hero:
        st.markdown(
            """
            <div class="cp-hero" style="margin-bottom:0.85rem;">
              <div>
                <div class="cp-brand-head"><span class="cp-kicker-dot"></span><span>Civic<em>Pulse</em></span></div>
                <h1 class="cp-title">Agreement <em>Auditor</em></h1>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    active_report = st.session_state.get("last_report")
    chat_domain_val = None if domain_opt == "auto" else domain_opt
    chat_state_val = state_opt.strip().lower() or None

    with st.container(key="law_chat_panel"):
        chat_backend = getattr(auditor, "chat_analyzer", None) or (
            auditor.analyzer if hasattr(auditor.analyzer, "chat_reply") else None
        )
        if isinstance(chat_backend, OllamaAnalyzer):
            chat_engine_lbl = f"Qwen ({chat_backend._pick_chat_model()})"
        elif chat_backend is not None:
            chat_engine_lbl = type(chat_backend).__name__.replace("Analyzer", "")
        else:
            chat_engine_lbl = "RAG Grounded"

        pending_question: str | None = None

        if st.session_state["show_law_chat"]:
            st.markdown(
                f'<div class="cp-chat-head">'
                f'<span class="cp-chat-title">Legal Assistant</span>'
                f'<span class="cp-chat-engine">{html.escape(chat_engine_lbl)}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            c_ctx, c_clr, c_cls = st.columns([3.8, 1.0, 1.0], vertical_alignment="center")
            with c_ctx:
                ctx_msg = (
                    f"{active_report.agreement_domain.title()} / {(active_report.detected_state or 'Central').title()} "
                    f"({len(active_report.findings)} clauses) + {len(auditor.statutes)} statutes"
                    if active_report is not None
                    else f"{len(auditor.statutes)} Indian statutes (Rental & Employment only)"
                )
                st.markdown(f'<div class="cp-sys-sub">{html.escape(ctx_msg)}</div>', unsafe_allow_html=True)
            with c_clr:
                if st.button("Clear", key="clear_chat_btn", use_container_width=True):
                    st.session_state["chat_history"] = []
                    st.rerun()
            with c_cls:
                if st.button("Hide", key="close_chat_panel_btn", use_container_width=True):
                    st.session_state["show_law_chat"] = False
                    st.rerun()

            quick_prompts = (
                [
                    ("Highest risks", "What are the highest risk clauses?"),
                    ("Counter-proposals", "Summarize key counter-proposals"),
                    ("State laws", "Which state laws apply here?"),
                ]
                if active_report is not None
                else [
                    ("Non-competes", "Are post-termination non-competes valid in India?"),
                    ("Utility cutoff", "Can a landlord cut off utilities for unpaid rent?"),
                    ("Entry notice", "What notice is required for landlord inspection?"),
                ]
            )
            qp_cols = st.columns(3)
            for idx, (short_lbl, full_q) in enumerate(quick_prompts):
                if qp_cols[idx].button(short_lbl, key=f"quick_chat_{idx}", use_container_width=True):
                    pending_question = full_q

            msg_box = st.container(height=250)
            with msg_box:
                if not st.session_state["chat_history"]:
                    st.caption("Ask about clauses in your agreement or Indian rental/employment statutes.")
                for msg in st.session_state["chat_history"]:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])
                        if msg["role"] == "assistant":
                            badges: list[str] = []
                            for cid in msg.get("matched_clauses", []):
                                badges.append(f'<span class="cp-cit">Clause {html.escape(cid)}</span>')
                            for cit in msg.get("citations", []):
                                badges.append(
                                    f'<span class="cp-cit">{html.escape(cit["act"])} | Sec. {html.escape(cit["section"])} [VERIFIED]</span>'
                                )
                            if badges:
                                st.markdown("".join(badges), unsafe_allow_html=True)

        c_bar, c_tog = st.columns([5.2, 1.2], vertical_alignment="center")
        with c_bar:
            with st.form("legal_chat_form", clear_on_submit=True, border=False):
                c_q, c_ask = st.columns([4.2, 1.3], vertical_alignment="center")
                with c_q:
                    user_q = st.text_input(
                        "Ask CivicPulse",
                        placeholder="Ask Legal Assistant about your agreement or Indian law...",
                        label_visibility="collapsed",
                    )
                with c_ask:
                    ask_submitted = st.form_submit_button(
                        "Ask", icon=":material/balance:", type="primary", use_container_width=True
                    )
        with c_tog:
            tog_lbl = "Hide" if st.session_state["show_law_chat"] else "History"
            if st.button(tog_lbl, key="toggle_law_chat", use_container_width=True):
                st.session_state["show_law_chat"] = not st.session_state["show_law_chat"]
                st.rerun()

        if ask_submitted and user_q.strip():
            pending_question = user_q.strip()

        if pending_question:
            st.session_state["show_law_chat"] = True
            prior_turns = [
                ChatTurn(role=m["role"], content=m["content"])
                for m in st.session_state["chat_history"]
                if m.get("role") in ("user", "assistant")
            ]
            with st.spinner("Generating RAG reply..."):
                chat_res = _run_audit_with_live_telemetry(
                    auditor.analyzer,
                    lambda: auditor.chat(
                        question=pending_question,
                        report=active_report,
                        history=prior_turns,
                        domain_override=chat_domain_val,
                        state_override=chat_state_val,
                    ),
                    telemetry_slot=telemetry_live_slot,
                    show_telemetry=show_sys,
                )
            st.session_state["chat_history"].append({"role": "user", "content": pending_question})
            st.session_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": chat_res.answer,
                    "matched_clauses": chat_res.matched_clauses,
                    "citations": [{"act": c.act, "section": c.section} for c in chat_res.citations],
                }
            )
            st.rerun()

    tab_audit, tab_statutes = st.tabs(["Audit Workspace", "Statute Corpus"])

    with tab_audit:
        has_report = st.session_state.get("last_report") is not None
        domain_val = None if domain_opt == "auto" else domain_opt
        state_val = state_opt.strip().lower() or None

        input_host = (
            st.expander("Change Agreement / Run Another Audit", expanded=False)
            if has_report
            else st.container()
        )
        with input_host:
            input_mode = st.radio(
                "Input",
                ["Upload File", "Paste Text", "Sample"],
                horizontal=True,
                label_visibility="collapsed",
            )

            if input_mode == "Upload File":
                exts = sorted(e.lstrip(".") for e in SUPPORTED_EXTENSIONS)
                c_up, c_btn = st.columns([4, 1], vertical_alignment="center")
                with c_up:
                    uploaded = st.file_uploader("Upload Agreement", type=exts, label_visibility="collapsed")
                with c_btn:
                    run_upload = st.button("Audit File", type="primary", disabled=(uploaded is None), use_container_width=True)
                if run_upload and uploaded is not None:
                    raw_bytes = uploaded.getvalue()
                    with st.spinner("Auditing clauses..."):
                        st.session_state["last_report"] = _run_audit_with_live_telemetry(
                            auditor.analyzer,
                            lambda: auditor.audit_bytes(
                                data=raw_bytes,
                                filename=uploaded.name,
                                domain_override=domain_val,
                                state_override=state_val,
                            ),
                            telemetry_slot=telemetry_live_slot,
                            show_telemetry=show_sys,
                        )
                        st.session_state["uploaded_pdf_bytes"] = (
                            raw_bytes if uploaded.name.lower().endswith(".pdf") else None
                        )
                        st.rerun()

            elif input_mode == "Paste Text":
                pasted = st.text_area("Clauses", height=180, placeholder="Paste agreement text or numbered clauses...", label_visibility="collapsed")
                if st.button("Audit Clauses", type="primary", use_container_width=True):
                    if not pasted.strip():
                        st.warning("Paste at least one clause first.")
                    else:
                        with st.spinner("Auditing clauses..."):
                            st.session_state["last_report"] = _run_audit_with_live_telemetry(
                                auditor.analyzer,
                                lambda: auditor.audit_text(
                                    pasted, domain_override=domain_val, state_override=state_val
                                ),
                                telemetry_slot=telemetry_live_slot,
                                show_telemetry=show_sys,
                            )
                        st.session_state["uploaded_pdf_bytes"] = None
                        st.rerun()

            else:
                col_s1, col_s2 = st.columns([4, 1], vertical_alignment="center")
                with col_s1:
                    sample_choice = st.selectbox(
                        "Sample",
                        ["sample_rental_agreement.txt", "sample_employment_agreement.txt"],
                        label_visibility="collapsed",
                    )
                sample_path = Path(PROJECT_ROOT) / "examples" / sample_choice
                with col_s2:
                    run_sample = st.button("Audit Sample", type="primary", use_container_width=True)
                if run_sample:
                    with st.spinner("Auditing clauses..."):
                        st.session_state["last_report"] = _run_audit_with_live_telemetry(
                            auditor.analyzer,
                            lambda: auditor.audit_file(
                                sample_path, domain_override=domain_val, state_override=state_val
                            ),
                            telemetry_slot=telemetry_live_slot,
                            show_telemetry=show_sys,
                        )
                    st.session_state["uploaded_pdf_bytes"] = None
                    st.rerun()

        if has_report:
            _render_report(st.session_state["last_report"])

    with tab_statutes:
        c1, c2 = st.columns([3, 1])
        with c1:
            q = st.text_input("Query", placeholder="Search Indian statutes (e.g. security deposit, restraint of trade)", label_visibility="collapsed")
        with c2:
            q_domain = st.selectbox("Domain Filter", ["general", "employment", "rental"], key="rag_dom", label_visibility="collapsed")
        if q.strip():
            hits = auditor.retriever.retrieve(
                query=q,
                domain=q_domain,
                detected_state=state_opt.strip().lower() or None,
                top_k=6,
            )
            for s in hits:
                st.markdown(
                    f'<div class="cp-statute-card">'
                    f'<div class="cp-card-head">'
                    f'<span class="cp-card-title">{html.escape(s.act)} — Sec. {html.escape(s.section)}</span>'
                    f'<span class="cp-cit">{html.escape(s.jurisdiction)}</span>'
                    f'</div>'
                    f'<div class="cp-plain" style="margin-top:0.35rem;">{html.escape(s.title)}: {html.escape(s.text)}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    if show_sys:
        with idle_dock_slot:
            _render_idle_telemetry_fragment(auditor.analyzer)


if __name__ == "__main__":
    main()
