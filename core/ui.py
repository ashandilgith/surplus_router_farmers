"""Shared Streamlit helpers: language toggle, sign-in state, colours."""
import streamlit as st

from core import db

LEVEL_COLOR = {"green": "#2E7D32", "yellow": "#F9A825", "red": "#C62828"}
LEVEL_LABEL = {
    "en": {"green": "Low risk", "yellow": "Watch", "red": "High glut risk"},
    "fil": {"green": "Mababa ang panganib", "yellow": "Bantayan", "red": "Mataas ang panganib"},
}

S = {
    "title": {"en": "AniCast — harvest price outlook", "fil": "AniCast — tantya ng presyo sa anihan"},
    "signed_in": {"en": "Signed in", "fil": "Naka-sign in"},
    "not_signed": {"en": "Not signed in", "fil": "Hindi pa naka-sign in"},
    "sign_out": {"en": "Sign out", "fil": "Mag-sign out"},
    "go_register": {"en": "Go to **Register / Sign in** in the menu.", "fil": "Pumunta sa **Register / Sign in** sa menu."},
}


def setup(page_title: str):
    st.set_page_config(page_title=f"AniCast · {page_title}", page_icon="🥬", layout="centered")
    if "lang" not in st.session_state:
        st.session_state.lang = "fil"
    with st.sidebar:
        choice = st.radio("Wika / Language", ["Filipino", "English"],
                          index=0 if st.session_state.lang == "fil" else 1, horizontal=True)
        st.session_state.lang = "fil" if choice == "Filipino" else "en"
        f = current_farmer()
        if f:
            st.success(f"{t('signed_in')}: {f.get('display_name') or ''} ({f['id_type'].upper()} ••••{f['id_last4']}) · {f['municipality']}")
            if st.button(t("sign_out")):
                st.session_state.pop("farmer_key", None)
                st.rerun()
        else:
            st.info(t("not_signed"))
        st.caption("Prototype · synthetic data · not for real decisions yet")
    return st.session_state.lang


def t(key: str) -> str:
    return S[key][st.session_state.get("lang", "fil")]


def current_farmer():
    k = st.session_state.get("farmer_key")
    return db.get_farmer(k) if k else None


def badge(level: str, lang: str) -> str:
    return (f"<span style='background:{LEVEL_COLOR[level]};color:white;padding:2px 8px;"
            f"border-radius:10px;font-size:0.85em'>{LEVEL_LABEL[lang][level]}</span>")
