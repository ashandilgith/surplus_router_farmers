"""AniCast home page.   Run:  streamlit run app.py"""
import streamlit as st

from core import service
from core.assistant import handle
from core.crops import CROPS
from core.ui import badge, setup, t

lang = setup("Home")
st.title(t("title"))

asof = service.as_of()
st.caption(("Datos hanggang linggo ng " if lang == "fil" else "Data through week of ") + f"{asof:%d %b %Y}")

st.subheader("Outlook (4 · 8 · 12 weeks)" if lang == "en" else "Tantya (4 · 8 · 12 linggo)")
fc = service.all_forecasts()
for ck, f in fc.items():
    c = CROPS[ck]
    with st.container(border=True):
        st.markdown(f"**{c.name_fil if lang == 'fil' else c.name_en}** · "
                    + ("puhunan" if lang == "fil" else "break-even") + f" ~₱{f.breakeven.iloc[0]:.0f}/kg")
        cols = st.columns(3)
        for col, (_, r) in zip(cols, f.iterrows()):
            col.markdown(f"{int(r.horizon_weeks)} {'linggo' if lang == 'fil' else 'wks'} · {r.week:%d %b}<br>"
                         f"<b>₱{r.p50:.0f}</b> <small>(₱{r.p10:.0f}–{r.p90:.0f})</small><br>{badge(r.level, lang)}",
                         unsafe_allow_html=True)

st.subheader("No internet? Text or call" if lang == "en" else "Walang internet? Mag-text o tumawag")
st.markdown(
    "Same answers by SMS, Facebook Messenger, or a phone call with a keypad menu. Try an SMS command here:"
    if lang == "en" else
    "Pareho ang sagot sa SMS, Facebook Messenger, o tawag (pipindot lang). Subukan ang SMS command dito:")
msg = st.text_input("SMS", placeholder="PRESYO REPOLYO · PAYO · TULONG")
if msg:
    key = st.session_state.get("farmer_key", "anon")
    if key != "anon":
        from core import db
        db.link_contact("web", key, key)
    st.code(handle(msg, "web", key).text, language=None)
