# AniCast — surplus router for vegetable farmers

Harvest price outlook and glut alerts for Benguet highland vegetables, built from a
planting registry farmers fill by voice call, SMS, Facebook Messenger or the web.

> Prototype. All data is simulated (`ml/synth.py`); crop costs in `core/crops.py`
> are placeholders. Do not use for real planting decisions yet.

## Quick start

```bash
pip install -r requirements.txt
python -m ml.train                      # ~30 s: backtest + models/anicast.joblib + models/metrics.json
streamlit run app.py                    # web app  http://localhost:8501
uvicorn channels.api:app --port 8080    # SMS / Messenger / voice webhooks
python -m pytest -q tests
```

Try the SMS engine without a gateway:

```bash
curl -X POST localhost:8080/sms -d from=+639171234567 -d "text=REHISTRO RSBSA 141101012000123 Atok"
curl -X POST localhost:8080/sms -d from=+639171234567 -d "text=TANIM REPOLYO 0.5"
curl -X POST localhost:8080/sms -d from=+639171234567 -d "text=PRESYO KAROT"
```

### Same-day surplus router (new)

Each morning, decides which trucks go to the trading post and which go to pre-booked
buyers, so the market price stays above break-even. In the simulation it cut farmers'
glut losses by ~69%. **Start with [docs/TUTORIAL_surplus_router.md](docs/TUTORIAL_surplus_router.md).**

```bash
curl -X POST localhost:8080/sms -d from=+639171234567 -d "text=BIYAHE REPOLYO 3"   # declare a truck
python -m channels.run_router            # 04:00 batch: route every declared truck, text the routes
python -m experiments.coordinate sens    # the counterfactual that justified building it
```

Web: page **Trading Post Router** (seed demo buyers → simulate a glut morning → run).

LGU dashboard passcode (dev): `lgu-demo` — set `ADMIN_PASSCODE` in production.

## Environment variables

| Name | Purpose |
| --- | --- |
| `DATABASE_URL` | SQLAlchemy URL. Default SQLite in `data/`. Postgres on Render / Cloud SQL. |
| `ID_HASH_SECRET` | Secret for hashing ID numbers. Long, random, never changed after launch. Same value on every service. |
| `ADMIN_PASSCODE` | LGU dashboard passcode (replace with IAP on GCP). |
| `MESSENGER_VERIFY_TOKEN`, `MESSENGER_PAGE_TOKEN` | Meta webhook verification and Send API token. |
| `VOICE_LANG` | Language code for spoken prompts (default `fil-PH`). |

## Layout

```
core/      config, crops, identity (ID -> HMAC), db, service (one API), assistant (SMS/chat engine), ui,
           router (pure routing logic), dispatch (router <-> DB, market context, messages)
experiments/  stagger.py, coordinate.py: counterfactual policy simulations
docs/      TUTORIAL_surplus_router.md
ml/        synth (simulated market), features (leak-free), models (4 models), train (backtest + fit)
channels/  api (FastAPI webhooks), push_alerts (weekly job), run_router (daily 04:00 job)
app.py, pages/   Streamlit web app
render.yaml, Dockerfile   deployment (Render blueprint; Cloud Run image)
```

See the system design document for the architecture, code walkthrough and ML guide.
