"""Morning batch at 04:00 Manila:  python -m channels.run_router [YYYY-MM-DD]
Render cron: "0 20 * * *" (UTC) | GCP: Cloud Scheduler -> Cloud Run job."""
import sys
from datetime import date, datetime

from core.dispatch import MNL, run_router

if __name__ == "__main__":
    day = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else datetime.now(MNL).date()
    for crop, r in run_router(day).items():
        print(f"{crop}: {r['trips']} trips, capacity {r['capacity_t']:.0f}t, routed {r['routed_t']:.0f}t, "
              f"price P{r['price_no_router']:.1f} -> P{r['price_with_router']:.1f}/kg")
