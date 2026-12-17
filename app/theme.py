"""Theme-aware design system for RepoLens.

Streamlit computes its theme on the server and does not expose it as CSS
custom properties, so a stylesheet that hardcodes colours breaks the moment
the user switches to the dark theme.

The effective theme is detected at runtime: a tiny component iframe reads the
computed background colour of the document body, converts it to a luminance and
tags the document with ``data-repolens-theme``. A ``MutationObserver`` keeps
the tag in sync when the theme changes. The stylesheet below then keys off
that attribute, so every surface has a light and a dark definition.

If the detector cannot run (a restrictive CSP, for instance) the document keeps
the light values - which is Streamlit's own default - so the UI still reads
correctly.
"""

from __future__ import annotations

import streamlit as st

THEME_DETECTOR_HEIGHT = 1

THEME_DETECTOR_HTML = """
<script>
(function () {
  const root = window.parent.document.documentElement;
  const target = window.parent.document.body;

  function luminance(rgb) {
    const channels = rgb.match(/[\\d.]+/g);
    if (!channels) return 1;
    const [r, g, b] = channels.slice(0, 3).map(Number);
    const mix = (c) => {
      const s = c / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * mix(r) + 0.7152 * mix(g) + 0.0722 * mix(b);
  }

  function detect() {
    if (!target) return;
    const bg = window.parent.getComputedStyle(target).backgroundColor;
    const dark = luminance(bg) < 0.5;
    const next = dark ? "dark" : "light";
    if (root.getAttribute("data-repolens-theme") !== next) {
      root.setAttribute("data-repolens-theme", next);
    }
  }

  detect();
  if (window.parent.MutationObserver) {
    const observer = new window.parent.MutationObserver(detect);
    observer.observe(target, { attributes: true, attributeFilter: ["class", "style"] });
  }
  window.setInterval(detect, 1000);
})();
</script>
"""

THEME_CSS = """
<style>
/* ------------------------------------------------------------------ *
 * RepoLens design system
 * Colours are defined per theme and read from the document attribute
 * that the theme detector sets.
 * ------------------------------------------------------------------ */

:root,
[data-repolens-theme="light"] {
  --rl-bg: #ffffff;
  --rl-surface: #f8fafc;
  --rl-surface-2: #f1f5f9;
  --rl-border: #e2e8f0;
  --rl-border-strong: #cbd5e1;
  --rl-text: #0f172a;
  --rl-text-muted: #64748b;
  --rl-accent: #4f46e5;
  --rl-accent-soft: rgba(79, 70, 229, 0.08);
  --rl-shadow: 0 1px 2px rgba(15, 23, 42, 0.06), 0 4px 12px rgba(15, 23, 42, 0.05);
  --rl-code-bg: #f8fafc;
}

[data-repolens-theme="dark"] {
  --rl-bg: #171614;
  --rl-surface: #1e1e1b;
  --rl-surface-2: #262624;
  --rl-border: #34342f;
  --rl-border-strong: #45453f;
  --rl-text: #edece8;
  --rl-text-muted: #9c9a93;
  --rl-accent: #8b85f5;
  --rl-accent-soft: rgba(139, 133, 245, 0.14);
  --rl-shadow: 0 1px 2px rgba(0, 0, 0, 0.4), 0 4px 14px rgba(0, 0, 0, 0.3);
  --rl-code-bg: #20201d;
}

/* Hide the theme detector frame. */
iframe[title="repolens-theme-detector"],
[data-testid="stIFrame"] iframe {
  position: absolute;
  width: 1px;
  height: 1px;
  opacity: 0;
  pointer-events: none;
  border: 0;
}

/* ---------------- Brand header ---------------- */
.repolens-brand {
  display: flex;
  align-items: baseline;
  gap: 0.65rem;
  margin: 0 0 0.15rem 0;
}
.repolens-brand__name {
  font-size: 2.15rem;
  font-weight: 750;
  letter-spacing: -0.03em;
  line-height: 1.1;
  color: var(--rl-text);
}
.repolens-brand__tagline {
  font-size: 1.02rem;
  font-weight: 500;
  color: var(--rl-text-muted);
}
.repolens-rule {
  height: 3px;
  width: 100%;
  border-radius: 3px;
  background: linear-gradient(90deg, #4f46e5 0%, #06b6d4 45%, #10b981 100%);
  margin: 0.35rem 0 0.9rem 0;
}
.repolens-lede {
  color: var(--rl-text-muted);
  font-size: 0.96rem;
  line-height: 1.6;
  margin-bottom: 1.1rem;
  max-width: 68ch;
}

/* ---------------- Cards ---------------- */
/* The transcript cards are Streamlit bordered containers, so the markdown
   inside them is rendered by Streamlit rather than injected as HTML. */
div[data-testid="stVerticalBlockBorderWrapper"]:has(.rl-card__label) {
  background: var(--rl-surface);
  border-color: var(--rl-border);
  border-radius: 0.7rem;
  box-shadow: var(--rl-shadow);
  padding: 0.9rem 1.05rem;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.rl-card__label) .stMarkdown p {
  font-size: 0.95rem;
  line-height: 1.65;
  color: var(--rl-text);
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.rl-card__label) table {
  font-size: 0.86rem;
  width: 100%;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.rl-card__label) th {
  text-align: left;
  color: var(--rl-text);
  border-bottom: 1px solid var(--rl-border-strong);
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.rl-card__label) td {
  border-bottom: 1px solid var(--rl-border);
  vertical-align: top;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.rl-card__label) code {
  background: var(--rl-accent-soft);
  color: var(--rl-accent);
}
/* The answer card carries an accent rule on the left. */
div[data-testid="stVerticalBlockBorderWrapper"]:has(.rl-card__label)
  > div:first-child {
  border-left: 4px solid var(--rl-accent);
  padding-left: 0.85rem;
  margin-left: -0.85rem;
}

.rl-card__label {
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--rl-text-muted);
  margin-bottom: 0.45rem;
}
.rl-card__meta {
  font-size: 0.78rem;
  color: var(--rl-text-muted);
  margin-top: 0.7rem;
  padding-top: 0.55rem;
  border-top: 1px solid var(--rl-border);
  display: flex;
  flex-wrap: wrap;
  gap: 0.9rem;
}
.rl-card__meta code {
  background: var(--rl-accent-soft);
  color: var(--rl-accent);
  padding: 0.1rem 0.35rem;
  border-radius: 0.25rem;
}

/* ---------------- Empty state ---------------- */
.rl-empty {
  border: 1px dashed var(--rl-border-strong);
  border-radius: 0.7rem;
  padding: 2.2rem 1.4rem;
  text-align: center;
  color: var(--rl-text-muted);
  background: var(--rl-surface);
}
.rl-empty__title {
  font-size: 1.05rem;
  font-weight: 650;
  color: var(--rl-text);
  margin-bottom: 0.35rem;
}
.rl-empty__body { font-size: 0.92rem; line-height: 1.6; }

/* ---------------- File tree ---------------- */
.rl-tree {
  font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, monospace;
  font-size: 0.82rem;
  line-height: 1.85;
  color: var(--rl-text);
}
.rl-tree__dir {
  font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, monospace;
  font-size: 0.8rem;
  font-weight: 600;
  color: var(--rl-text-muted);
  padding: 0.1rem 0 0.1rem 0.35rem;
}
.rl-tree__file { display: inline-block; }
.rl-tree__badge {
  font-size: 0.68rem;
  font-weight: 700;
  color: var(--rl-accent);
  background: var(--rl-accent-soft);
  border-radius: 0.8rem;
  padding: 0 0.45rem;
  margin-left: 0.45rem;
  vertical-align: 1px;
}

/* The file list is a column of buttons. Flatten them into rows so they read
   as a file tree rather than a stack of controls. The directory rows carry
   .rl-tree__dir, which identifies the block that holds the list. */
div[data-testid="stVerticalBlock"]:has(.rl-tree__dir) button {
  justify-content: flex-start;
  font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, monospace;
  font-size: 0.79rem;
  font-weight: 450;
  color: var(--rl-text);
  background: transparent;
  border: 1px solid transparent;
  box-shadow: none;
  padding: 0.15rem 0.45rem;
  min-height: 1.55rem;
  transition: background 0.12s ease, border-color 0.12s ease;
}
div[data-testid="stVerticalBlock"]:has(.rl-tree__dir) button:hover {
  background: var(--rl-accent-soft);
  border-color: var(--rl-border);
  transform: none;
  box-shadow: none;
  color: var(--rl-accent);
}
div[data-testid="stVerticalBlock"]:has(.rl-tree__dir) button:focus-visible {
  border-color: var(--rl-accent);
  color: var(--rl-accent);
}

/* ---------------- Sidebar polish ---------------- */
section[data-testid="stSidebar"] .rl-sidebar-note {
  font-size: 0.8rem;
  color: var(--rl-text-muted);
  line-height: 1.55;
  padding: 0.55rem 0.7rem;
  background: var(--rl-surface);
  border: 1px solid var(--rl-border);
  border-radius: 0.5rem;
  margin-top: 0.4rem;
}
section[data-testid="stSidebar"] h3 {
  font-size: 0.95rem !important;
  letter-spacing: -0.01em;
}

/* ---------------- Buttons ---------------- */
.stButton > button {
  border-radius: 0.5rem;
  font-weight: 600;
  transition: transform 0.08s ease, box-shadow 0.15s ease;
}
.stButton > button:hover {
  transform: translateY(-1px);
  box-shadow: var(--rl-shadow);
}
.stButton > button[kind="primary"] {
  box-shadow: 0 1px 2px rgba(79, 70, 229, 0.22);
}

/* ---------------- Inputs ---------------- */
.stTextInput input, .stTextArea textarea {
  border-radius: 0.5rem !important;
}

/* ---------------- Tabs ---------------- */
button[data-baseweb="tab"] {
  font-weight: 600;
  letter-spacing: -0.01em;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
  background-color: var(--rl-accent);
}

/* ---------------- Code and dataframes ---------------- */
[data-testid="stCode"] {
  border-radius: 0.55rem;
  border: 1px solid var(--rl-border);
}
[data-testid="stDataFrame"] {
  border-radius: 0.55rem;
  overflow: hidden;
}

/* ---------------- Metrics ---------------- */
[data-testid="stMetric"] {
  background: var(--rl-surface);
  border: 1px solid var(--rl-border);
  border-radius: 0.65rem;
  padding: 0.75rem 0.9rem;
}
[data-testid="stMetricLabel"] p { color: var(--rl-text-muted) !important; }

/* ---------------- Divider ---------------- */
hr { border-color: var(--rl-border); }
</style>
"""


def apply_theme() -> None:
    """Install the theme detector and the design system stylesheet."""
    # The detector needs a same-origin frame so its script can read the parent
    # document. st.iframe is the current API for that; st.components.v1.html
    # is the deprecated one and is kept only as a fallback for older Streamlit
    # releases, where it still works but prints a warning.
    if hasattr(st, "iframe"):
        st.iframe(
            THEME_DETECTOR_HTML,
            width=1,
            height=THEME_DETECTOR_HEIGHT,
            alt="",
        )
    else:  # pragma: no cover - only on Streamlit < 1.68
        import streamlit.components.v1 as components

        components.html(
            f'<iframe title="repolens-theme-detector"></iframe>{THEME_DETECTOR_HTML}',
            height=THEME_DETECTOR_HEIGHT,
        )
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def brand_header(lede: str) -> None:
    """Render the product header."""
    st.markdown(
        """
        <div class="repolens-brand">
          <span class="repolens-brand__name">RepoLens</span>
          <span class="repolens-brand__tagline">GitHub Repo Explainer</span>
        </div>
        <div class="repolens-rule"></div>
        <div class="repolens-lede">
          Point it at a GitHub repository and ask questions about the code.
          RepoLens clones the repo, splits it into chunks, embeds them, stores
          the vectors in Chroma, and answers each question from the retrieved
          passages.
        </div>
        """,
        unsafe_allow_html=True,
    )
    if lede:
        st.markdown(f'<div class="repolens-lede">{lede}</div>', unsafe_allow_html=True)


def answer_card(
    answer: str,
    meta: list[tuple[str, str]] | None = None,
    key: str = "rl-answer",
) -> None:
    """Render an answer inside a themed card.

    The answer is handed to Streamlit's markdown renderer rather than injected
    as HTML, so tables, lists, headings and code blocks in the model's reply
    are formatted the way the model wrote them.
    """
    with st.container(border=True, key=key):
        st.markdown('<div class="rl-card__label">Answer</div>', unsafe_allow_html=True)
        st.markdown(answer)
        if meta:
            st.markdown(_meta_html(meta), unsafe_allow_html=True)


def question_card(
    question: str,
    meta: list[tuple[str, str]] | None = None,
    key: str = "rl-question",
) -> None:
    """Render a question inside a themed card."""
    with st.container(border=True, key=key):
        st.markdown('<div class="rl-card__label">Question</div>', unsafe_allow_html=True)
        st.markdown(question)
        if meta:
            st.markdown(_meta_html(meta), unsafe_allow_html=True)


def _meta_html(meta: list[tuple[str, str]]) -> str:
    """Render the small label/value chips under a card."""
    chips = "".join(f"<span><code>{label}</code> {value}</span>" for label, value in meta)
    return f'<div class="rl-card__meta">{chips}</div>'


def transcript_entry(
    question: str,
    answer: str,
    question_meta: list[tuple[str, str]] | None = None,
    answer_meta: list[tuple[str, str]] | None = None,
    error: str = "",
    key: str = "rl-entry",
) -> None:
    """Render one question and its answer as a transcript entry."""
    question_card(question, question_meta, key=f"{key}-q")
    if error:
        st.error(error)
    elif answer:
        answer_card(answer, answer_meta, key=f"{key}-a")


def empty_state(title: str, body: str) -> None:
    """Render a themed empty state."""
    st.markdown(
        f"""
        <div class="rl-empty">
          <div class="rl-empty__title">{title}</div>
          <div class="rl-empty__body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
