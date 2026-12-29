"""Run every topic: python -m hoops.topics [name ...]"""

import importlib
import sys

ORDER = ["preprocessing", "statistics", "clustering", "classification", "regression",
         "association", "time_series", "possessions", "sequences", "team_seasons",
         "win_probability", "tuning", "team_comparison"]

for name in sys.argv[1:] or ORDER:
    print(f"\n######## {name}", flush=True)
    importlib.import_module(f"{__package__}.{name}").main()
