import plotly.graph_objects as go
import streamlit as st

from core import service
from core.crops import CROPS
from core.ui import LEVEL_COLOR, setup

lang = setup("Prices")
fil = lang == "fil"
st.title("Presyo" if fil else "Prices")
crop = st.selectbox("Pananim" if fil else "Crop", list(CROPS),
                    format_func=lambda k: CROPS[k].name_fil if fil else CROPS[k].name_en)

hist = service.price_history(crop, 104)
f = service.all_forecasts()[crop]
last = hist.iloc[-1]
xs = [last.week] + list(f.week)
fig = go.Figure()
fig.add_trace(go.Scatter(x=hist.week, y=hist.price, name="Farmgate", line=dict(color="#37474F")))
fig.add_trace(go.Scatter(x=xs + xs[::-1], y=[last.price] + list(f.p90) + list(f.p10[::-1]) + [last.price],
                         fill="toself", fillcolor="rgba(30,136,229,0.18)", line=dict(width=0),
                         name="P10–P90", hoverinfo="skip"))
fig.add_trace(go.Scatter(x=xs, y=[last.price] + list(f.p50), name="P50", line=dict(color="#1E88E5", dash="dash")))
fig.add_trace(go.Scatter(x=f.week, y=f.p50, mode="markers", showlegend=False,
                         marker=dict(size=12, color=[LEVEL_COLOR[l] for l in f.level])))
fig.add_hline(y=f.breakeven.iloc[0], line_dash="dot", line_color="#C62828",
              annotation_text="puhunan / break-even", annotation_position="bottom left")
fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="₱/kg",
                  legend=dict(orientation="h", y=-0.15))
st.plotly_chart(fig, width="stretch")
st.caption("Ang kulay ng tuldok = panganib ng sobrang suplay. Ang asul na banda ay 80% na saklaw."
           if fil else "Dot colour = glut risk. Blue band = 80% range (calibrated).")
