"""Run the whole analysis: python -m hoops"""

import json

from . import data, model, players, plots
from .config import PROCESSED, REPORTS, TABLES


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    shots = data.load_shots()
    print(f"{len(shots):,} field-goal attempts")

    metrics, best, test_p = model.evaluate(shots)
    print(metrics.round(4).to_string(index=False), f"\nChosen on validation: {best}")
    metrics.round(4).to_csv(TABLES / "model_metrics.csv", index=False)

    shots["xp"] = model.out_of_fold(shots, best)
    table = players.shrink(players.player_seasons(shots))
    table.round(4).to_csv(TABLES / "player_seasons.csv", index=False)

    stable = players.year_to_year(table)
    stable.round(3).to_csv(TABLES / "stability.csv", index=False)
    moved = players.step_up(table)
    moved.round(4).to_csv(TABLES / "step_up.csv", index=False)

    summary = {
        "shots": len(shots),
        "games": int(shots["game_id"].nunique()),
        "best_model": best,
        "step_up_players": len(moved),
        "step_up_xpps": moved[["xpps_cup", "xpps_league"]].mean().round(3).to_dict(),
        "step_up_making": moved[["making_cup", "making_league"]].mean().round(3).to_dict(),
        "step_up_making_correlation": round(moved["making_cup"].corr(moved["making_league"]), 3),
        "step_up_xpps_correlation": round(moved["xpps_cup"].corr(moved["xpps_league"]), 3),
    }
    (REPORTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(stable.round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))

    keep = ["competition", "season", "player_id", "player", "coord_x", "coord_y",
            "made", "value", "xp"]
    shots[keep].to_pickle(PROCESSED / "shots.pkl")

    plots.shot_value_map(shots)
    plots.three_point_trend(shots)
    plots.calibration(shots.loc[shots["season"] >= model.TEST_FROM, "made"], test_p)
    plots.stability(stable)


if __name__ == "__main__":
    main()
