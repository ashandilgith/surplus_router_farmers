"""Weekly job: warn every farmer whose harvest lands in a yellow/red week.

Run weekly after the models refresh (Render cron job / GCP Cloud Scheduler ->
Cloud Run job):   python -m channels.push_alerts

Pushing matters more than pulling: research on voice advisory (Ama Krushi, India)
found farmers listened to most of the content in about 10 of 45-50 calls per
season, so the system must reach out at the moments that count, not wait to be asked.
"""
from datetime import date

from core import db, service
from core.assistant import LEVEL_TXT, _peso
from core.crops import CROPS


def build_alerts() -> int:
    p = db.upcoming_harvests()
    if p.empty:
        return 0
    p = p[p.expected_harvest >= date.today()]
    n = 0
    for _, r in p.iterrows():
        o = service.harvest_outlook(r.crop, r.expected_harvest)
        if o["level"] == "green":
            continue
        farmer = db.get_farmer(r.farmer_key)
        lang = farmer.get("language") or "fil"
        name = CROPS[r.crop].name_fil if lang == "fil" else CROPS[r.crop].name_en
        if lang == "fil":
            body = (f"BABALA AniCast: {name} na aanihin {r.expected_harvest:%d %b}: {LEVEL_TXT['fil'][o['level']]}. "
                    f"Tantya {_peso(o['p10'])}-{_peso(o['p90'])}/kg, puhunan {_peso(o['breakeven'])}. "
                    f"Kausapin ang inyong MAO/kooperatiba tungkol sa buyer o cold storage.")
        else:
            body = (f"AniCast ALERT: {name} harvest {r.expected_harvest:%d %b}: {LEVEL_TXT['en'][o['level']]}. "
                    f"Expected {_peso(o['p10'])}-{_peso(o['p90'])}/kg vs cost {_peso(o['breakeven'])}. "
                    f"Talk to your MAO/coop about buyers or cold storage.")
        for ct in db.contacts_for(r.farmer_key):
            db.queue_message(ct["channel"], ct["address"], body)
            n += 1
    return n


if __name__ == "__main__":
    print(f"queued {build_alerts()} alert messages")
