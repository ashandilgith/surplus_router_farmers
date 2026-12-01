import streamlit as st

from core import db, identity
from core.assistant import MUNICIPALITIES
from core.ui import setup

lang = setup("Register")
fil = lang == "fil"
st.title("Magparehistro / Mag-sign in" if fil else "Register / Sign in")
st.write("Gamitin ang numero sa alinmang ID na hawak mo. Hindi namin itinatago ang buong numero."
         if fil else "Use the number on any ID you have. We never store the full number.")

labels = {k: v[0] for k, v in identity.ID_TYPES.items()}
id_type = st.selectbox("Uri ng ID" if fil else "ID type", list(labels), format_func=labels.get, index=1)
id_number = st.text_input("Numero ng ID" if fil else "ID number", type="password")

if id_number:
    ok, norm = identity.validate(id_type, id_number)
    if not ok:
        st.error(norm)
        st.stop()
    key = identity.farmer_key(id_type, norm)
    existing = db.get_farmer(key)
    if existing:
        if st.button("Mag-sign in" if fil else "Sign in", type="primary"):
            st.session_state.farmer_key = key
            st.success("Welcome back!")
            st.rerun()
    else:
        with st.form("reg"):
            name = st.text_input("Pangalan (opsyonal)" if fil else "Name (optional)")
            town = st.selectbox("Bayan" if fil else "Municipality", MUNICIPALITIES, index=MUNICIPALITIES.index("Atok"))
            brgy = st.text_input("Barangay")
            phone = st.text_input("Cellphone para sa SMS babala (opsyonal)" if fil else "Mobile no. for SMS alerts (optional)",
                                  placeholder="09XXXXXXXXX")
            consent = st.checkbox(
                "Pumapayag akong gamitin ang aking datos sa pagtatanim para sa tantya ng presyo at babala, "
                "ayon sa Data Privacy Act (RA 10173)." if fil else
                "I agree my planting data is used for price forecasts and alerts under the Data Privacy Act (RA 10173).")
            if st.form_submit_button("Magparehistro" if fil else "Register", type="primary"):
                if not consent:
                    st.error("Kailangan ang pahintulot." if fil else "Consent is required.")
                    st.stop()
                db.create_farmer(key, id_type, identity.last4(norm), name, town, brgy, phone, lang)
                if phone:
                    db.link_contact("sms", "+63" + identity.normalise(phone).lstrip("+").removeprefix("63").lstrip("0"), key)
                st.session_state.farmer_key = key
                st.success("Rehistrado!" if fil else "Registered!")
                st.rerun()
