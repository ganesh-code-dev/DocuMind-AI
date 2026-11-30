"""Premium Streamlit interface for the DocuMind AI document agent."""

from __future__ import annotations

from collections.abc import Sequence
import html
from typing import Any

import streamlit as st

from documind_ai.ai_agent import AgentResponse, DocuMindAgent


PAGE_TITLE = "DocuMind AI"
UPLOAD_KEY_PREFIX = "document_uploader"
UPLOADER_RESET_KEY = "uploader_reset_id"
THEME_KEY = "theme_mode"
THEME_TOGGLE_KEY = "theme_toggle_button"


def configure_page() -> None:
    """Configure the browser page before rendering Streamlit elements."""
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def _theme_tokens(theme: str) -> str:
    """Return the semantic CSS tokens for the selected application theme."""
    if theme == "light":
        values = {
            "dm-bg": "#f6f5fb",
            "dm-app-bg": "radial-gradient(circle at 78% -8%, rgba(154, 114, 255, 0.12), transparent 33rem), #f6f5fb",
            "dm-surface": "#ffffff",
            "dm-surface-2": "#faf8ff",
            "dm-surface-3": "#f0ebff",
            "dm-sidebar-bg": "linear-gradient(180deg, #fbfaff 0%, #f2f0fa 100%)",
            "dm-header-bg": "rgba(246, 245, 251, 0.82)",
            "dm-violet": "#7449d8",
            "dm-violet-bright": "#653bc5",
            "dm-violet-soft": "rgba(116, 73, 216, 0.10)",
            "dm-brand-gradient": "linear-gradient(145deg, #a17bff, #6f46cf)",
            "dm-welcome-icon-bg": "linear-gradient(145deg, rgba(116, 73, 216, 0.13), rgba(103, 62, 201, 0.08))",
            "dm-text": "#211b32",
            "dm-muted": "#686278",
            "dm-faint": "#8b849b",
            "dm-border": "rgba(89, 66, 151, 0.15)",
            "dm-border-strong": "rgba(103, 67, 194, 0.29)",
            "dm-success": "#16845d",
            "dm-warning": "#a66710",
            "dm-shadow": "0 20px 70px rgba(62, 45, 111, 0.12)",
            "dm-upload-bg": "linear-gradient(145deg, #ffffff, #f4efff)",
            "dm-upload-hover": "linear-gradient(145deg, #ffffff, #ede5ff)",
            "dm-file-bg": "rgba(116, 73, 216, 0.045)",
            "dm-metric-bg": "linear-gradient(145deg, #ffffff, #f8f5ff)",
            "dm-welcome-bg": "linear-gradient(145deg, #ffffff, #f8f5ff)",
            "dm-example-bg": "rgba(116, 73, 216, 0.06)",
            "dm-example-text": "#4b4162",
            "dm-chat-bg": "rgba(255, 255, 255, 0.86)",
            "dm-chat-user-bg": "rgba(116, 73, 216, 0.09)",
            "dm-expander-bg": "rgba(255, 255, 255, 0.80)",
            "dm-input-bg": "rgba(255, 255, 255, 0.96)",
            "dm-button-bg": "linear-gradient(135deg, #8b62ed, #6338c4)",
            "dm-button-shadow": "0 8px 24px rgba(89, 51, 178, 0.16)",
            "dm-alert-bg": "#f4f0ff",
            "dm-alert-border": "rgba(116, 73, 216, 0.22)",
            "dm-control-bg": "#ffffff",
            "dm-control-hover": "#f0eaff",
            "dm-popover-bg": "#ffffff",
            "dm-expander-hover-bg": "#f2edff",
            "dm-brand-shadow": "0 12px 30px rgba(116, 69, 224, 0.20)",
            "dm-dock-bg": "rgba(246, 245, 251, 0.98)",
            "dm-dock-shadow": "0 -14px 36px rgba(62, 45, 111, 0.10)",
            "dm-chat-submit-bg": "#eee8ff",
            "dm-chat-submit-hover": "#e2d7ff",
            "dm-chat-submit-text": "#653bc5",
            "dm-chat-submit-disabled": "rgba(116, 73, 216, 0.08)",
            "dm-chat-submit-disabled-text": "#a49ab8",
        }
    else:
        values = {
            "dm-bg": "#090a12",
            "dm-app-bg": "radial-gradient(circle at 78% -8%, rgba(113, 75, 205, 0.25), transparent 33rem), radial-gradient(circle at 10% 22%, rgba(71, 49, 143, 0.10), transparent 28rem), #090a12",
            "dm-surface": "#141526",
            "dm-surface-2": "#1b1a31",
            "dm-surface-3": "#24203f",
            "dm-sidebar-bg": "linear-gradient(180deg, #121321 0%, #0d0e17 100%)",
            "dm-header-bg": "rgba(9, 10, 18, 0.74)",
            "dm-violet": "#9a72ff",
            "dm-violet-bright": "#c6aaff",
            "dm-violet-soft": "rgba(154, 114, 255, 0.14)",
            "dm-brand-gradient": "linear-gradient(145deg, #b18cff, #6e48dc)",
            "dm-welcome-icon-bg": "linear-gradient(145deg, rgba(154, 114, 255, 0.24), rgba(103, 62, 201, 0.19))",
            "dm-text": "#f6f4ff",
            "dm-muted": "#aaa8bd",
            "dm-faint": "#77758d",
            "dm-border": "rgba(196, 171, 255, 0.15)",
            "dm-border-strong": "rgba(196, 171, 255, 0.28)",
            "dm-success": "#73d6ad",
            "dm-warning": "#f0be72",
            "dm-shadow": "0 20px 70px rgba(0, 0, 0, 0.30)",
            "dm-upload-bg": "linear-gradient(145deg, rgba(37, 30, 69, 0.72), rgba(20, 18, 36, 0.78))",
            "dm-upload-hover": "linear-gradient(145deg, rgba(47, 36, 86, 0.82), rgba(22, 19, 42, 0.88))",
            "dm-file-bg": "rgba(255, 255, 255, 0.025)",
            "dm-metric-bg": "linear-gradient(145deg, rgba(31, 27, 55, 0.92), rgba(17, 18, 31, 0.96))",
            "dm-welcome-bg": "linear-gradient(145deg, rgba(27, 24, 49, 0.90), rgba(15, 16, 28, 0.88))",
            "dm-example-bg": "rgba(154, 114, 255, 0.07)",
            "dm-example-text": "#d8ceef",
            "dm-chat-bg": "rgba(19, 19, 34, 0.72)",
            "dm-chat-user-bg": "rgba(43, 31, 80, 0.46)",
            "dm-expander-bg": "rgba(24, 22, 42, 0.72)",
            "dm-input-bg": "rgba(19, 18, 33, 0.92)",
            "dm-button-bg": "linear-gradient(135deg, #9a72ff, #6941ca)",
            "dm-button-shadow": "0 8px 24px rgba(89, 51, 178, 0.20)",
            "dm-alert-bg": "rgba(115, 214, 173, 0.10)",
            "dm-alert-border": "rgba(115, 214, 173, 0.25)",
            "dm-control-bg": "#141526",
            "dm-control-hover": "#24203f",
            "dm-popover-bg": "#141526",
            "dm-expander-hover-bg": "#231d3e",
            "dm-brand-shadow": "0 12px 30px rgba(116, 69, 224, 0.28)",
            "dm-dock-bg": "rgba(9, 10, 18, 0.98)",
            "dm-dock-shadow": "0 -14px 36px rgba(0, 0, 0, 0.30)",
            "dm-chat-submit-bg": "#2a2148",
            "dm-chat-submit-hover": "#3a2b65",
            "dm-chat-submit-text": "#c6aaff",
            "dm-chat-submit-disabled": "#2b2a3b",
            "dm-chat-submit-disabled-text": "#77758d",
        }

    return "\n".join(f"            --{name}: {value};" for name, value in values.items())


def inject_theme(theme: str) -> None:
    """Apply semantic colors for the selected light or dark theme."""
    color_scheme = "light" if theme == "light" else "dark"
    st.markdown(
        f"<style>\n        :root {{ color-scheme: {color_scheme}; }}\n        :root {{\n"
        + _theme_tokens(theme)
        + "\n        }\n"
        + """

        html, body, [class*="css"] {
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }

        [data-testid="stAppViewContainer"] {
            background: var(--dm-app-bg);
            color: var(--dm-text);
        }

        [data-testid="stHeader"] {
            background: var(--dm-header-bg);
        }

        [data-testid="stSidebar"] {
            background: var(--dm-sidebar-bg);
            border-right: 1px solid var(--dm-border);
        }

        [data-testid="stSidebar"] > div:first-child {
            padding: 1.4rem 1.15rem 2rem;
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] label {
            color: var(--dm-text);
        }

        .main .block-container {
            max-width: 1440px;
            padding: 2.15rem clamp(1.1rem, 3.4vw, 4rem) 4rem;
        }

        h1, h2, h3, h4 {
            color: var(--dm-text) !important;
            letter-spacing: -0.035em;
        }

        p, li {
            color: var(--dm-muted);
        }

        .dm-brand-header {
            align-items: center;
            display: flex;
            gap: 0.85rem;
            margin-bottom: 2.4rem;
        }

        .dm-brand-mark {
            align-items: center;
            background: var(--dm-brand-gradient);
            border: 1px solid rgba(225, 214, 255, 0.34);
            border-radius: 15px;
            box-shadow: var(--dm-brand-shadow);
            color: #fff;
            display: flex;
            flex: 0 0 auto;
            font-size: 0.92rem;
            font-weight: 850;
            height: 46px;
            justify-content: center;
            letter-spacing: -0.08em;
            width: 46px;
        }

        .dm-brand-copy {
            min-width: 0;
        }

        .dm-brand-name {
            color: var(--dm-text);
            font-size: 1.12rem;
            font-weight: 780;
            letter-spacing: -0.035em;
            line-height: 1.1;
        }

        .dm-brand-name span {
            color: var(--dm-violet-bright);
        }

        .dm-brand-subtitle {
            color: var(--dm-muted);
            font-size: 0.78rem;
            margin-top: 0.3rem;
        }

        .dm-brand-badge {
            align-items: center;
            border: 1px solid var(--dm-border);
            border-radius: 999px;
            color: var(--dm-muted);
            display: flex;
            font-size: 0.67rem;
            font-weight: 750;
            letter-spacing: 0.08em;
            margin-left: auto;
            padding: 0.48rem 0.72rem;
            white-space: nowrap;
        }

        .dm-live-dot {
            background: var(--dm-success);
            border-radius: 50%;
            box-shadow: 0 0 0 4px rgba(115, 214, 173, 0.10);
            display: inline-block;
            height: 6px;
            margin-right: 0.48rem;
            width: 6px;
        }

        .dm-page-intro {
            margin-bottom: 1.65rem;
        }

        .dm-page-kicker,
        .dm-sidebar-kicker,
        .dm-section-label {
            color: var(--dm-violet-bright);
            font-size: 0.68rem;
            font-weight: 800;
            letter-spacing: 0.15em;
            text-transform: uppercase;
        }

        .dm-page-intro h1 {
            font-size: clamp(2rem, 4vw, 3.25rem);
            line-height: 1.03;
            margin: 0.45rem 0 0.7rem;
        }

        .dm-page-intro p {
            font-size: 1rem;
            margin: 0;
            max-width: 640px;
        }

        .dm-sidebar-brand {
            align-items: center;
            display: flex;
            gap: 0.7rem;
            margin-bottom: 1.55rem;
        }

        .dm-sidebar-mark {
            align-items: center;
            background: var(--dm-violet-soft);
            border: 1px solid var(--dm-border-strong);
            border-radius: 11px;
            color: var(--dm-violet-bright);
            display: flex;
            font-size: 0.76rem;
            font-weight: 850;
            height: 34px;
            justify-content: center;
            width: 34px;
        }

        .dm-sidebar-name {
            color: var(--dm-text);
            font-size: 1rem;
            font-weight: 780;
        }

        .dm-sidebar-caption {
            color: var(--dm-faint);
            font-size: 0.69rem;
            margin-top: 0.13rem;
        }

        .dm-sidebar-section {
            border-top: 1px solid var(--dm-border);
            margin-top: 1.25rem;
            padding-top: 1.2rem;
        }

        .dm-section-label {
            margin: 0 0 0.65rem;
        }

        .dm-upload-note {
            color: var(--dm-faint);
            font-size: 0.72rem;
            line-height: 1.5;
            margin: 0.55rem 0 0.75rem;
        }

        [data-testid="stFileUploader"] {
            background: var(--dm-upload-bg);
            border: 1px dashed var(--dm-border-strong);
            border-radius: 16px;
            padding: 0.25rem;
            transition: border-color 180ms ease, background 180ms ease, transform 180ms ease;
        }

        [data-testid="stFileUploader"]:hover {
            background: var(--dm-upload-hover);
            border-color: rgba(198, 170, 255, 0.55);
            transform: translateY(-1px);
        }

        [data-testid="stFileUploader"] section {
            border: 0;
        }

        [data-testid="stFileUploader"] small {
            color: var(--dm-faint);
        }

        .stButton > button {
            background: var(--dm-button-bg);
            border: 1px solid rgba(224, 213, 255, 0.30);
            border-radius: 11px;
            box-shadow: var(--dm-button-shadow);
            color: #fff;
            font-weight: 750;
            min-height: 2.55rem;
            transition: border-color 180ms ease, box-shadow 180ms ease, transform 180ms ease;
        }

        .stButton > button:hover {
            border-color: var(--dm-violet-bright);
            box-shadow: 0 12px 30px rgba(115, 70, 221, 0.32);
            color: #fff;
            transform: translateY(-1px);
        }

        .dm-file-row {
            align-items: center;
            background: var(--dm-file-bg);
            border: 1px solid rgba(196, 171, 255, 0.09);
            border-radius: 10px;
            display: flex;
            gap: 0.48rem;
            margin: 0.42rem 0;
            min-width: 0;
            padding: 0.56rem 0.62rem;
        }

        .dm-file-icon {
            align-items: center;
            background: rgba(115, 214, 173, 0.12);
            border-radius: 7px;
            color: var(--dm-success);
            display: flex;
            flex: 0 0 auto;
            font-size: 0.72rem;
            font-weight: 850;
            height: 22px;
            justify-content: center;
            width: 22px;
        }

        .dm-file-name {
            color: var(--dm-text);
            flex: 1;
            font-size: 0.73rem;
            min-width: 0;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }

        .dm-file-state {
            color: var(--dm-success);
            font-size: 0.64rem;
            font-weight: 750;
            white-space: nowrap;
        }

        [data-testid="stMetric"] {
            background: var(--dm-metric-bg);
            border: 1px solid var(--dm-border);
            border-radius: 17px;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.16);
            min-height: 108px;
            padding: 1rem 1.1rem;
            transition: border-color 180ms ease, transform 180ms ease;
        }

        [data-testid="stMetric"]:hover {
            border-color: var(--dm-border-strong);
            transform: translateY(-2px);
        }

        [data-testid="stMetricLabel"] {
            color: var(--dm-muted) !important;
            font-size: 0.72rem !important;
            font-weight: 650 !important;
        }

        [data-testid="stMetricValue"] {
            color: var(--dm-violet-bright) !important;
            font-size: 1.45rem !important;
            font-weight: 780 !important;
        }

        [data-testid="stMetricDelta"] {
            display: none;
        }

        .dm-metric-caption {
            color: var(--dm-faint);
            font-size: 0.68rem;
            margin: -0.7rem 0 1.5rem;
        }

        .dm-welcome {
            background: var(--dm-welcome-bg);
            border: 1px solid var(--dm-border);
            border-radius: 22px;
            box-shadow: var(--dm-shadow);
            margin: 1.7rem 0 1rem;
            padding: clamp(1.4rem, 4vw, 2.35rem);
            text-align: center;
        }

        .dm-welcome-icon {
            align-items: center;
            background: var(--dm-welcome-icon-bg);
            border: 1px solid var(--dm-border-strong);
            border-radius: 17px;
            color: var(--dm-violet-bright);
            display: inline-flex;
            font-size: 1.35rem;
            height: 52px;
            justify-content: center;
            margin-bottom: 0.75rem;
            width: 52px;
        }

        .dm-welcome h2 {
            font-size: clamp(1.3rem, 2.5vw, 1.85rem);
            margin: 0;
        }

        .dm-welcome p {
            margin: 0.55rem auto 1.4rem;
            max-width: 570px;
        }

        .dm-example-grid {
            display: grid;
            gap: 0.7rem;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            text-align: left;
        }

        .dm-example {
            background: var(--dm-example-bg);
            border: 1px solid var(--dm-border);
            border-radius: 12px;
            color: var(--dm-example-text);
            font-size: 0.78rem;
            line-height: 1.45;
            padding: 0.75rem 0.85rem;
        }

        .dm-example span {
            color: var(--dm-violet-bright);
            display: block;
            font-size: 0.65rem;
            font-weight: 800;
            letter-spacing: 0.1em;
            margin-bottom: 0.3rem;
            text-transform: uppercase;
        }

        [data-testid="stChatMessage"] {
            background: var(--dm-chat-bg);
            border: 1px solid var(--dm-border);
            border-radius: 17px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.12);
            margin-bottom: 0.8rem;
            padding: 0.7rem 1rem;
        }

        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            background: var(--dm-chat-user-bg);
            border-color: rgba(154, 114, 255, 0.23);
        }

        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
            color: var(--dm-text);
            line-height: 1.65;
        }

        .dm-answer-label,
        .dm-sources-label {
            color: var(--dm-violet-bright);
            font-size: 0.67rem;
            font-weight: 800;
            letter-spacing: 0.13em;
            margin: 0.15rem 0 0.55rem;
            text-transform: uppercase;
        }

        .dm-sources-label {
            border-top: 1px solid var(--dm-border);
            margin-top: 1.1rem;
            padding-top: 1rem;
        }

        [data-testid="stExpander"] {
            background: var(--dm-expander-bg);
            border: 1px solid var(--dm-border);
            border-radius: 13px;
            margin: 0.5rem 0;
            transition: border-color 180ms ease, background 180ms ease;
        }

        [data-testid="stExpander"]:hover {
            background: var(--dm-expander-hover-bg);
            border-color: var(--dm-border-strong);
        }

        .dm-passage-label {
            color: var(--dm-faint);
            font-size: 0.64rem;
            font-weight: 800;
            letter-spacing: 0.12em;
            margin-bottom: 0.35rem;
            text-transform: uppercase;
        }

        [data-testid="stChatInput"] {
            background: var(--dm-input-bg);
            border: 1px solid var(--dm-border-strong);
            border-radius: 16px;
            box-shadow: 0 12px 40px rgba(0, 0, 0, 0.22);
        }

        /* Streamlit's fixed bottom dock and the inner chat field wrapper have
           their own native-theme backgrounds; keep them on our token system. */
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div {
            background: var(--dm-dock-bg) !important;
            background-color: var(--dm-dock-bg) !important;
            box-shadow: var(--dm-dock-shadow);
        }

        [data-testid="stBottom"] > div {
            border-top: 1px solid var(--dm-border) !important;
        }

        [data-testid="stBottomBlockContainer"] {
            background: transparent !important;
            background-color: transparent !important;
        }

        [data-testid="stChatInput"] > div {
            background: var(--dm-input-bg) !important;
            background-color: var(--dm-input-bg) !important;
            border: 1px solid var(--dm-border-strong) !important;
            border-radius: 14px !important;
        }

        [data-testid="stChatInput"]:focus-within {
            border-color: var(--dm-violet);
            box-shadow: 0 0 0 3px rgba(154, 114, 255, 0.13), 0 12px 40px rgba(0, 0, 0, 0.22);
        }

        [data-testid="stAlert"] {
            background: var(--dm-alert-bg) !important;
            border: 1px solid var(--dm-alert-border) !important;
            border-radius: 13px;
        }

        [data-testid="stFileUploaderDropzone"] {
            background: transparent !important;
            border: 0 !important;
        }

        [data-testid="stChatInput"] textarea,
        [data-testid="stChatInput"] input,
        [data-testid="stChatInput"] textarea:focus {
            background: transparent !important;
            color: var(--dm-text) !important;
        }

        [data-testid="stChatInputTextArea"],
        [data-testid="stChatInputTextArea"]:focus {
            background: var(--dm-input-bg) !important;
            color: var(--dm-text) !important;
        }

        [data-testid="stChatInputSubmitButton"] {
            background: var(--dm-chat-submit-bg) !important;
            border: 1px solid var(--dm-border) !important;
            border-radius: 10px !important;
            color: var(--dm-chat-submit-text) !important;
        }

        [data-testid="stChatInputSubmitButton"]:hover:not(:disabled) {
            background: var(--dm-chat-submit-hover) !important;
            border-color: var(--dm-violet) !important;
        }

        [data-testid="stChatInputSubmitButton"]:disabled {
            background: var(--dm-chat-submit-disabled) !important;
            color: var(--dm-chat-submit-disabled-text) !important;
            opacity: 1 !important;
        }

        [data-testid="stChatInput"] textarea::placeholder,
        [data-testid="stChatInput"] input::placeholder {
            color: var(--dm-faint) !important;
        }

        [data-testid="stFileUploader"] button,
        [data-testid="stFileUploader"] span,
        [data-testid="stFileUploader"] small {
            color: var(--dm-muted) !important;
        }

        [data-testid="stAlert"] p,
        [data-testid="stAlert"] div {
            color: var(--dm-text) !important;
        }

        [data-testid="stAppViewContainer"] input,
        [data-testid="stAppViewContainer"] textarea,
        [data-testid="stAppViewContainer"] select,
        [data-baseweb="input"],
        [data-baseweb="textarea"],
        [data-baseweb="select"] > div,
        [data-testid="stFileUploaderDropzone"] {
            background: var(--dm-control-bg) !important;
            border-color: var(--dm-border) !important;
            color: var(--dm-text) !important;
        }

        [data-baseweb="popover"] > div,
        [role="dialog"] {
            background: var(--dm-popover-bg) !important;
            color: var(--dm-text) !important;
        }

        [data-baseweb="popover"] *,
        [role="dialog"] * {
            color: var(--dm-text);
        }

        [data-testid="stFileUploaderDropzone"]:hover,
        [data-baseweb="input"]:focus-within,
        [data-baseweb="textarea"]:focus-within {
            background: var(--dm-control-hover) !important;
            border-color: var(--dm-violet) !important;
        }

        [data-testid="stBaseButton-secondary"] {
            background: var(--dm-surface-2) !important;
            border-color: var(--dm-border-strong) !important;
            box-shadow: none !important;
            color: var(--dm-text) !important;
        }

        div[data-testid="stAppViewContainer"] [data-testid="stChatInput"] [data-testid="stChatInputTextArea"],
        div[data-testid="stAppViewContainer"] [data-testid="stChatInput"] [data-testid="stChatInputTextArea"]:focus {
            background: var(--dm-input-bg) !important;
            color: var(--dm-text) !important;
        }

        .dm-muted {
            color: var(--dm-faint);
        }

        @media (max-width: 768px) {
            .main .block-container {
                padding: 1.3rem 0.85rem 3rem;
            }

            .dm-brand-badge {
                display: none;
            }

            .dm-brand-header {
                margin-bottom: 1.6rem;
            }

            .dm-brand-subtitle {
                font-size: 0.7rem;
            }

            .dm-example-grid {
                grid-template-columns: 1fr;
            }

            [data-testid="stMetric"] {
                min-height: 88px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_session_state() -> None:
    """Create stable session-owned agent, upload, chat, and metric state."""
    if "agent" not in st.session_state:
        st.session_state.agent = DocuMindAgent()
    if "upload_signature" not in st.session_state:
        st.session_state.upload_signature = ()
    if UPLOADER_RESET_KEY not in st.session_state:
        st.session_state[UPLOADER_RESET_KEY] = 0
    if THEME_KEY not in st.session_state:
        st.session_state[THEME_KEY] = "dark"
    if "selected_document_names" not in st.session_state:
        st.session_state.selected_document_names = []
    if "processed_document_names" not in st.session_state:
        st.session_state.processed_document_names = []
    if "processing_errors" not in st.session_state:
        st.session_state.processing_errors = []
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "questions_asked" not in st.session_state:
        st.session_state.questions_asked = 0


def _reset_session() -> None:
    """Clear the agent, uploads, chat history, and session statistics."""
    st.session_state.agent = DocuMindAgent()
    st.session_state.upload_signature = ()
    st.session_state.selected_document_names = []
    st.session_state.processed_document_names = []
    st.session_state.processing_errors = []
    st.session_state.messages = []
    st.session_state.questions_asked = 0
    # Do not mutate widget-bound uploader state. A new key on rerun resets it.
    st.session_state[UPLOADER_RESET_KEY] += 1


def _clear_documents() -> None:
    """Clear indexed documents while preserving the question counter."""
    st.session_state.agent = DocuMindAgent()
    st.session_state.upload_signature = ()
    st.session_state.selected_document_names = []
    st.session_state.processed_document_names = []
    st.session_state.processing_errors = []
    st.session_state.messages = []


def _upload_signature(uploaded_files: Sequence[Any]) -> tuple[tuple[str, int, str], ...]:
    """Build a stable signature so unchanged uploads are not reprocessed."""
    return tuple(
        (
            str(getattr(uploaded_file, "name", "unnamed document")),
            int(getattr(uploaded_file, "size", 0) or 0),
            str(getattr(uploaded_file, "file_id", "")),
        )
        for uploaded_file in uploaded_files
    )


def _process_uploads(uploaded_files: Sequence[Any]) -> None:
    """Create a fresh agent index for the current uploader selection."""
    fresh_agent = DocuMindAgent()
    selected_names = [
        str(getattr(uploaded_file, "name", "unnamed document"))
        for uploaded_file in uploaded_files
    ]

    with st.spinner("Reading documents and building the VSM index..."):
        processed_names = fresh_agent.upload_and_process_documents(uploaded_files)

    st.session_state.agent = fresh_agent
    st.session_state.selected_document_names = selected_names
    st.session_state.processed_document_names = processed_names
    st.session_state.processing_errors = list(fresh_agent.processing_errors)
    st.session_state.messages = []


def render_brand_header() -> None:
    """Render the high-level product identity and VSM status."""
    brand_col, toggle_col = st.columns([8, 2], gap="small")
    with brand_col:
        st.markdown(
            """
            <div class="dm-brand-header">
                <div class="dm-brand-mark">DM</div>
                <div class="dm-brand-copy">
                    <div class="dm-brand-name">DocuMind <span>AI</span></div>
                    <div class="dm-brand-subtitle">Intelligent Document Retrieval Using Vector Space Model</div>
                </div>
                <div class="dm-brand-badge"><span class="dm-live-dot"></span>TF-IDF ACTIVE</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with toggle_col:
        is_dark = st.session_state[THEME_KEY] == "dark"
        toggle_label = "☼  Light mode" if is_dark else "☾  Dark mode"
        if st.button(
            toggle_label,
            key=THEME_TOGGLE_KEY,
            use_container_width=True,
            help="Switch between the dark and light DocuMind themes.",
        ):
            st.session_state[THEME_KEY] = "light" if is_dark else "dark"
            st.rerun()


def render_sidebar() -> None:
    """Render the upload workspace, status list, and safe reset control."""
    with st.sidebar:
        st.markdown(
            """
            <div class="dm-sidebar-brand">
                <div class="dm-sidebar-mark">DM</div>
                <div>
                    <div class="dm-sidebar-name">DocuMind AI</div>
                    <div class="dm-sidebar-caption">Knowledge workspace</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("↺  Clear session", use_container_width=True):
            _reset_session()
            st.rerun()

        st.markdown('<div class="dm-sidebar-section">', unsafe_allow_html=True)
        st.markdown('<div class="dm-section-label">Document workspace</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="dm-upload-note">Drop your PDF and TXT files here. Multiple files are supported and indexed together.</div>',
            unsafe_allow_html=True,
        )

        uploader_key = f"{UPLOAD_KEY_PREFIX}_{st.session_state[UPLOADER_RESET_KEY]}"
        uploaded_files = st.file_uploader(
            "Upload PDF or TXT documents",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key=uploader_key,
            label_visibility="collapsed",
            help="You can upload multiple PDF and TXT documents at once.",
        )
        st.markdown(
            '<div class="dm-upload-note">PDF / TXT · Multiple files · VSM indexing</div>',
            unsafe_allow_html=True,
        )
        current_files = list(uploaded_files or [])
        signature = _upload_signature(current_files)

        if signature != st.session_state.upload_signature:
            if current_files:
                st.session_state.upload_signature = signature
                _process_uploads(current_files)
            else:
                _clear_documents()

        selected_names = st.session_state.selected_document_names
        processed_names = set(st.session_state.processed_document_names)
        processing_errors = st.session_state.processing_errors

        st.markdown('<div class="dm-section-label">Index status</div>', unsafe_allow_html=True)
        if selected_names:
            for name in selected_names:
                safe_name = html.escape(name)
                if name in processed_names:
                    st.markdown(
                        f'<div class="dm-file-row"><span class="dm-file-icon">✓</span><span class="dm-file-name">{safe_name}</span><span class="dm-file-state">Indexed</span></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="dm-file-row"><span class="dm-file-icon">!</span><span class="dm-file-name">{safe_name}</span><span class="dm-file-state">Review</span></div>',
                        unsafe_allow_html=True,
                    )
        else:
            st.markdown(
                '<div class="dm-upload-note">No documents indexed yet. Your workspace is ready.</div>',
                unsafe_allow_html=True,
            )

        if processing_errors:
            st.warning(f"{len(processing_errors)} document(s) could not be processed.")
            for error in processing_errors:
                st.caption(f"⚠ {error}")

        st.caption(
            f"Similarity threshold: {st.session_state.agent.similarity_threshold:.2f} · Top results: 3"
        )
        st.markdown('</div>', unsafe_allow_html=True)


def render_statistics() -> None:
    """Render compact dashboard cards for the current VSM workspace."""
    agent: DocuMindAgent = st.session_state.agent
    documents_col, chunks_col, method_col, status_col = st.columns(4, gap="medium")
    documents_col.metric("▣  Documents uploaded", agent.document_count)
    chunks_col.metric("◈  Total chunks indexed", agent.chunk_count)
    method_col.metric("✦  Retrieval method", "TF-IDF")
    status_col.metric("●  Indexing status", "Ready" if agent.document_count else "Waiting")
    st.markdown(
        '<div class="dm-metric-caption">Classical vector retrieval · cosine similarity · original passages preserved</div>',
        unsafe_allow_html=True,
    )


def render_welcome() -> None:
    """Render a quiet onboarding panel before the first question."""
    if st.session_state.messages:
        return

    st.markdown(
        """
        <div class="dm-welcome">
            <div class="dm-welcome-icon">✦</div>
            <h2>Ask your documents anything.</h2>
            <p>Upload a knowledge source, then explore it with transparent TF-IDF retrieval grounded in the original text.</p>
            <div class="dm-example-grid">
                <div class="dm-example"><span>Try asking</span>What is the candidate's educational qualification?</div>
                <div class="dm-example"><span>Try asking</span>Which university is mentioned in the document?</div>
                <div class="dm-example"><span>Try asking</span>What skills or experience are listed?</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_response(response: AgentResponse) -> None:
    """Render a grounded answer and clean, expandable source details."""
    st.markdown('<div class="dm-answer-label">Extractive answer</div>', unsafe_allow_html=True)
    if response.has_sufficient_information:
        st.markdown(response.answer)
    else:
        st.warning(response.answer)

    if response.relevant_passages:
        st.markdown('<div class="dm-sources-label">Source details</div>', unsafe_allow_html=True)
        st.caption("Ranked by cosine similarity · concise original-text extracts")
        for result in response.relevant_passages:
            label = (
                f"{result.source}  ·  Chunk {result.chunk_index}  ·  "
                f"Similarity {result.score:.3f}"
            )
            with st.expander(label, expanded=False):
                st.markdown('<div class="dm-passage-label">Original passage extract</div>', unsafe_allow_html=True)
                st.markdown(result.passage)
    elif response.has_sufficient_information is False:
        st.caption("No passage met the configured similarity threshold.")

    if response.processing_errors:
        with st.expander("Document processing notices"):
            for error in response.processing_errors:
                st.warning(error)


def render_chat_history() -> None:
    """Render prior user questions and grounded assistant responses."""
    for message in st.session_state.messages:
        with st.chat_message("user"):
            st.markdown(message["question"])
        with st.chat_message("assistant"):
            render_response(message["response"])


def main() -> None:
    """Run the DocuMind AI Streamlit application."""
    configure_page()
    initialize_session_state()
    inject_theme(st.session_state[THEME_KEY])
    render_sidebar()

    render_brand_header()
    st.markdown(
        """
        <div class="dm-page-intro">
            <div class="dm-page-kicker">Knowledge workspace</div>
            <h1>Search your documents with clarity.</h1>
            <p>Ask precise questions across your uploaded files and inspect the source passages behind every result.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_statistics()

    if st.session_state.agent.document_count:
        st.success(
            f"{st.session_state.agent.document_count} document(s) indexed and ready for questions.",
            icon="✅",
        )
    else:
        render_welcome()

    render_chat_history()

    question = st.chat_input("Ask a question about your uploaded documents...")
    if question is not None:
        with st.spinner("Searching the indexed passages..."):
            response = st.session_state.agent.ask(question)
        st.session_state.questions_asked += 1
        st.session_state.messages.append(
            {
                "question": question,
                "response": response,
            }
        )
        st.rerun()


if __name__ == "__main__":
    main()
