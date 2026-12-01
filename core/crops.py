"""Crop catalogue for Benguet highland vegetables.

All agronomic and cost numbers are ILLUSTRATIVE PLACEHOLDERS for the prototype.
Before real use, replace them with DA-CAR / Benguet State University cost-of-
production studies and PSA yield data.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Crop:
    key: str
    name_en: str
    name_fil: str
    maturity_weeks: int        # planting -> harvest
    yield_t_per_ha: float      # marketable yield
    cost_per_kg: float         # production + hauling to trading post, PHP/kg, at fuel index 1.0
    base_area_ha_week: float   # typical hectares planted per week province-wide (synthetic)
    base_price: float          # typical farmgate PHP/kg when supply == demand (synthetic)


CROPS = {
    "cabbage": Crop("cabbage", "Cabbage", "Repolyo", 13, 30.0, 17.0, 50, 28.0),
    "carrot":  Crop("carrot",  "Carrot",  "Karot",   14, 25.0, 28.0, 60, 45.0),
    "potato":  Crop("potato",  "Potato",  "Patatas", 15, 18.0, 34.0, 40, 55.0),
    "pechay":  Crop("pechay",  "Chinese cabbage (pechay Baguio)", "Pechay Baguio", 8, 25.0, 15.0, 40, 24.0),
}

CROP_KEYS = list(CROPS)


def breakeven(crop_key: str, fuel_index: float = 1.0) -> float:
    """Break-even farmgate price. ~30% of the cost is fuel-linked (hauling, inputs)."""
    c = CROPS[crop_key]
    return c.cost_per_kg * (0.7 + 0.3 * fuel_index)
