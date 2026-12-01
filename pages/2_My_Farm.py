from datetime import date

import streamlit as st

from core import db, service
from core.crops import CROPS
from core.ui import badge, current_farmer, setup, t

lang = setup("My farm")
fil = lang == "fil"
st.title("Aking Bukid" if fil else "My farm")
farmer = current_farmer()
if not farmer:
    st.warning(t("go_register"))
    st.stop()

with st.form("plant"):
    st.subheader("Itala ang tanim" if fil else "Log a planting")
    crop = st.selectbox("Pananim" if fil else "Crop", list(CROPS),
                        format_func=lambda k: CROPS[k].name_fil if fil else CROPS[k].name_en)
    unit = st.radio("Sukat" if fil else "Unit", ["sqm", "ha"], horizontal=True)
    area = st.number_input("Lawak" if fil else "Area", min_value=0.0, value=1000.0 if unit == "sqm" else 0.1, step=100.0 if unit == "sqm" else 0.05)
    planted = st.date_input("Petsa ng tanim" if fil else "Planting date", value=date.today(), max_value=date.today())
    if st.form_submit_button("I-save" if fil else "Save", type="primary"):
        ha = area / 10000 if unit == "sqm" else area
        if ha <= 0:
            st.error("Lagyan ng lawak." if fil else "Enter an area.")
        else:
            h = db.add_planting(farmer["farmer_key"], crop, ha, planted)
            st.success((f"Naitala. Tantyang ani: {h:%d %b %Y}" if fil else f"Saved. Expected harvest: {h:%d %b %Y}"))

st.subheader("Aking mga tanim at babala" if fil else "My plantings and alerts")
p = db.farmer_plantings(farmer["farmer_key"])
if p.empty:
    st.info("Wala pa." if fil else "None yet.")
for _, r in p.iterrows():
    with st.container(border=True):
        name = CROPS[r.crop].name_fil if fil else CROPS[r.crop].name_en
        st.markdown(f"**{name}** · {r.area_ha:g} ha · " + ("tanim" if fil else "planted") + f" {r.planted_on:%d %b} → "
                    + ("ani" if fil else "harvest") + f" **{r.expected_harvest:%d %b %Y}**")
        if r.expected_harvest >= date.today():
            o = service.harvest_outlook(r.crop, r.expected_harvest)
            st.markdown(f"₱{o['p10']:.0f}–₱{o['p90']:.0f}/kg ({'gitna' if fil else 'median'} ₱{o['p50']:.0f}) · "
                        + ("puhunan" if fil else "break-even") + f" ₱{o['breakeven']:.0f} · {badge(o['level'], lang)}",
                        unsafe_allow_html=True)
            if o["level"] != "green":
                st.caption("Tip: makipag-usap sa MAO/kooperatiba tungkol sa buyer, cold storage, o pag-ani nang paunti-unti."
                           if fil else "Tip: talk to your MAO/co-op about buyers, cold storage, or staggering harvest.")

st.subheader("Kung magtatanim ngayon" if fil else "If you plant this week")
a = service.planting_advice()
for _, r in a.iterrows():
    st.markdown(f"{r.name_fil if fil else r.name_en}: ~₱{r.p50:.0f}/kg vs "
                + ("puhunan" if fil else "cost") + f" ₱{r.breakeven:.0f} · {badge(r.level, lang)}", unsafe_allow_html=True)
st.caption("Tantya ~12 linggo mula ngayon." if fil else "Outlook ~12 weeks ahead.")
