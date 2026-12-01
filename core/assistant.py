"""Channel-agnostic conversation engine.

SMS, Messenger and the web "chat" box all send plain text here and get plain
text back. The voice line uses the same functions through a keypad menu.
Commands work in Filipino or English; replies follow the language used.

    REG RSBSA 141101012000123 Atok     register / link this phone
    PRESYO REPOLYO   | PRICE CABBAGE   price outlook
    TANIM KAROT 0.5  | PLANT CARROT 2000SQM   log a planting (ha by default)
    ALERTO           | ALERTS          outlook for my own harvests
    PAYO             | ADVICE          what to plant this week
    BIYAHE REPOLYO 3 | TRIP CABBAGE 3  truck (tonnes) going to the trading post -> route
    TULONG           | HELP
    STOP                               unlink this phone

Replies are kept under ~300 characters (2 SMS) wherever possible.
"""
import re
from dataclasses import dataclass
from datetime import date

from core import db, identity, service
from core.crops import CROPS

MUNICIPALITIES = ["Atok", "Bakun", "Bokod", "Buguias", "Itogon", "Kabayan", "Kapangan",
                  "Kibungan", "La Trinidad", "Mankayan", "Sablan", "Tuba", "Tublay"]

CROP_ALIASES = {
    "repolyo": "cabbage", "cabbage": "cabbage", "kolis": "cabbage",
    "karot": "carrot", "carrot": "carrot", "carrots": "carrot",
    "patatas": "potato", "potato": "potato", "potatoes": "potato",
    "pechay": "pechay", "wombok": "pechay", "petsay": "pechay", "chinese": "pechay",
}

CMD = {
    "reg": ("reg", "en"), "register": ("reg", "en"), "rehistro": ("reg", "fil"),
    "price": ("price", "en"), "presyo": ("price", "fil"),
    "plant": ("plant", "en"), "tanim": ("plant", "fil"),
    "alerts": ("alerts", "en"), "alert": ("alerts", "en"), "alerto": ("alerts", "fil"),
    "advice": ("advice", "en"), "payo": ("advice", "fil"),
    "help": ("help", "en"), "tulong": ("help", "fil"),
    "biyahe": ("trip", "fil"), "trip": ("trip", "en"), "truck": ("trip", "en"),
    "stop": ("stop", "en"),
}

LEVEL_TXT = {
    "en": {"green": "LOW risk", "yellow": "WATCH", "red": "HIGH glut risk"},
    "fil": {"green": "mababa ang panganib", "yellow": "BANTAYAN", "red": "MATAAS ang panganib ng sobrang suplay"},
}

T = {
    "help": {
        "en": "AniCast: PRICE CABBAGE | PLANT CARROT 0.5 | TRIP CABBAGE 3 | ALERTS | ADVICE | REG RSBSA <no.> <town>. STOP to unlink.",
        "fil": "AniCast: PRESYO REPOLYO | TANIM KAROT 0.5 | BIYAHE REPOLYO 3 | ALERTO | PAYO | REHISTRO RSBSA <numero> <bayan>. STOP para tumigil.",
    },
    "need_reg": {
        "en": "Please register first: REG <ID type> <ID number> <town>. ID types: RSBSA, PHILSYS, VOTERS, DRIVERS, POSTAL, BRGY.",
        "fil": "Magparehistro muna: REHISTRO <uri ng ID> <numero> <bayan>. Uri: RSBSA, PHILSYS, VOTERS, DRIVERS, POSTAL, BRGY.",
    },
    "unknown_crop": {
        "en": "Which crop? REPOLYO/CABBAGE, KAROT/CARROT, PATATAS/POTATO, PECHAY.",
        "fil": "Anong pananim? REPOLYO, KAROT, PATATAS, PECHAY.",
    },
}


@dataclass
class Reply:
    text: str
    lang: str


def _crop(tokens):
    for t in tokens:
        if t.lower() in CROP_ALIASES:
            return CROP_ALIASES[t.lower()]
    return None


def _area_ha(tokens):
    """'0.5' -> 0.5 ha;  '2000sqm' / '2000 sqm' / '2000 m2' -> 0.2 ha."""
    joined = " ".join(tokens).lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(sqm|m2|sq\.?m|metro|ha|hectare|ektarya)?", joined)
    if not m:
        return None
    val, unit = float(m.group(1)), m.group(2) or "ha"
    ha = val / 10000 if unit.startswith(("sq", "m")) else val
    return ha if 0 < ha <= 50 else None


def _tonnes(tokens):
    """'3' or '3t' -> 3.0 tonnes;  '2500kg' / '2500 kg' -> 2.5;  '40 sako' (bags of ~25 kg) -> 1.0."""
    joined = " ".join(tokens).lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(t|tons?|tonelada|kg|kilos?|sako|sacks?|bags?)?\b", joined)
    if not m:
        return None
    val, unit = float(m.group(1)), (m.group(2) or "t")
    t = val / 1000 if unit.startswith("k") else val * 0.025 if unit.startswith(("sa", "ba")) else val
    return t if 0 < t <= 30 else None


def _peso(x):
    return f"P{x:,.0f}"


def price_text(crop: str, lang: str) -> str:
    f = service.all_forecasts()[crop]
    c = CROPS[crop]
    name = c.name_fil if lang == "fil" else c.name_en
    now = service.price_history(crop, 1).price.iloc[0]
    parts = []
    for _, r in f.iterrows():
        parts.append(f"{int(r.horizon_weeks)}wk {_peso(r.p10)}-{_peso(r.p90)} ({LEVEL_TXT[lang][r.level]})")
    be = _peso(f.breakeven.iloc[0])
    if lang == "fil":
        return f"{name}: ngayon {_peso(now)}/kg. Tantya: " + "; ".join(parts) + f". Puhunan ~{be}/kg."
    return f"{name}: now {_peso(now)}/kg. Outlook: " + "; ".join(parts) + f". Break-even ~{be}/kg."


def advice_text(lang: str) -> str:
    a = service.planting_advice()
    best = a.iloc[0]
    items = [f"{(r.name_fil if lang == 'fil' else r.name_en.split(' (')[0])} ~{_peso(r.p50)} ({'puhunan' if lang == 'fil' else 'cost'} {_peso(r.breakeven)})"
             for _, r in a.iterrows()]
    head = "Kung magtatanim ngayon (12 linggo):" if lang == "fil" else "If you plant now (12 wks):"
    risky = a[a.level == "red"]
    warn = ""
    if len(risky):
        names = ", ".join(risky.name_fil if lang == "fil" else risky.name_en)
        warn = f" Iwasan muna: {names}." if lang == "fil" else f" Avoid for now: {names}."
    return f"{head} " + "; ".join(items) + "." + warn


def alerts_text(farmer: dict, lang: str) -> str:
    p = db.farmer_plantings(farmer["farmer_key"])
    p = p[p.expected_harvest >= date.today()] if not p.empty else p
    if p.empty:
        return ("Wala pang nakatalang tanim. Halimbawa: TANIM REPOLYO 0.5" if lang == "fil"
                else "No plantings logged yet. Example: PLANT CABBAGE 0.5")
    lines = []
    for _, r in p.head(3).iterrows():
        o = service.harvest_outlook(r.crop, r.expected_harvest)
        name = CROPS[r.crop].name_fil if lang == "fil" else CROPS[r.crop].name_en
        lines.append(f"{name} ani {r.expected_harvest:%d %b}: {_peso(o['p10'])}-{_peso(o['p90'])}/kg, "
                     f"{LEVEL_TXT[lang][o['level']]}")
    return " | ".join(lines)


def handle(text: str, channel: str, address: str) -> Reply:
    tokens = (text or "").strip().split()
    if not tokens:
        return Reply(T["help"]["fil"], "fil")
    cmd, lang = CMD.get(tokens[0].lower(), (None, "fil"))
    args = tokens[1:]
    farmer = db.farmer_by_contact(channel, address)
    if not farmer and channel in ("sms", "voice"):   # same phone number, either channel
        farmer = db.farmer_by_contact("voice" if channel == "sms" else "sms", address)
    if farmer and cmd is None:
        lang = farmer.get("language") or "fil"

    if cmd == "help" or cmd is None:
        return Reply(T["help"][lang], lang)

    if cmd == "reg":
        if len(args) < 3:
            return Reply(T["need_reg"][lang], lang)
        id_type = args[0].lower()
        ok, norm = identity.validate(id_type, args[1])
        if not ok:
            return Reply(norm, lang)
        town = " ".join(args[2:]).title()
        if town not in MUNICIPALITIES:
            return Reply(("Hindi kilala ang bayan. " if lang == "fil" else "Unknown town. ")
                         + ", ".join(MUNICIPALITIES), lang)
        key = identity.farmer_key(id_type, norm)
        if not db.get_farmer(key):
            db.create_farmer(key, id_type, identity.last4(norm), None, town, None,
                             address if channel in ("sms", "voice") else None, lang)
        db.link_contact(channel, address, key)
        return Reply(("Rehistrado! " if lang == "fil" else "Registered! ") + T["help"][lang], lang)

    if cmd == "price":
        crop = _crop(args)
        return Reply(price_text(crop, lang) if crop else T["unknown_crop"][lang], lang)

    if cmd == "advice":
        return Reply(advice_text(lang), lang)

    if not farmer:
        return Reply(T["need_reg"][lang], lang)

    if cmd == "plant":
        crop, area = _crop(args), _area_ha([a for a in args if a.lower() not in CROP_ALIASES])
        if not crop:
            return Reply(T["unknown_crop"][lang], lang)
        if not area:
            return Reply("Ilang ektarya? Hal: TANIM REPOLYO 0.5 o 2000SQM" if lang == "fil"
                         else "How much area? e.g. PLANT CABBAGE 0.5 or 2000SQM", lang)
        harvest = db.add_planting(farmer["farmer_key"], crop, area, date.today())
        o = service.harvest_outlook(crop, harvest)
        msg = (f"Naitala: {area:g} ha. Ani ~{harvest:%d %b}. Tantyang presyo {_peso(o['p10'])}-{_peso(o['p90'])}/kg, "
               f"{LEVEL_TXT['fil'][o['level']]}." if lang == "fil" else
               f"Logged {area:g} ha. Harvest ~{harvest:%d %b}. Expected {_peso(o['p10'])}-{_peso(o['p90'])}/kg, "
               f"{LEVEL_TXT['en'][o['level']]}.")
        return Reply(msg, lang)

    if cmd == "trip":
        from core import dispatch
        crop = _crop(args)
        tonnes = _tonnes([a for a in args if a.lower() not in CROP_ALIASES])
        if not crop:
            return Reply(T["unknown_crop"][lang], lang)
        if not tonnes:
            return Reply("Ilang tonelada? Hal: BIYAHE REPOLYO 3 o 2500KG" if lang == "fil"
                         else "How many tonnes? e.g. TRIP CABBAGE 3 or 2500KG", lang)
        _, day, late = dispatch.declare_trip(farmer["farmer_key"], crop, tonnes, notify=False)
        if late is not None:          # morning batch already ran: routed right away, this reply is the route
            legs, price = late
            return Reply(dispatch.route_text(crop, day, legs, price, lang), lang)
        return Reply((f"Naitala: {tonnes:g}t para sa {day:%d %b}. Ipapadala ang ruta bago mag-4AM." if lang == "fil"
                      else f"Logged {tonnes:g}t for {day:%d %b}. Your route arrives before 4AM."), lang)

    if cmd == "alerts":
        return Reply(alerts_text(farmer, lang), lang)

    if cmd == "stop":
        with db.engine.begin() as c:
            c.execute(db.contacts.delete().where((db.contacts.c.channel == channel)
                                                 & (db.contacts.c.address == address)))
        return Reply("Natanggal na ang numerong ito." if lang == "fil" else "This number is unlinked.", lang)

    return Reply(T["help"][lang], lang)
