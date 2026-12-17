"""Collects the results the Referee Court page shows in its calibration tab into results/court.json.

    python scripts/court_data.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from calib37 import estimate as E  # noqa: E402
from calib37 import run as R  # noqa: E402

RES = ROOT / "results"


def main():
    prof = json.loads((RES / "mystery-A.profile.json").read_text())
    fit = json.loads((RES / "mystery-A.fit.json").read_text())
    chk = json.loads((RES / "checks.json").read_text())
    D, sd = fit["tem"]["focal_spread_A"], fit["sd"]["focal_spread_A"]
    ridge = E.ridge_expected_scores(D, max(sd, 0.05), R.ALLOWED)
    syn = []
    for p in sorted(RES.glob("synthetic_*.json")):
        syn += [dict(total=r["score"]["total"], per=r["score"]["per_parameter"]) for r in json.loads(p.read_text())]
    cx = {}
    for p in sorted(RES.glob("crossexam*.json")):
        r = json.loads(p.read_text())
        cx[p.stem] = dict(reality=r["reality"], rows=r["rows"], deviance_per_px=r["deviance_per_px"])
    out = dict(profile={k: prof[k] for k in R.ALLOWED}, sd=fit["sd"], focal_spread=D, deviance_per_px={k: fit[k]["deviance_per_px"] for k in ("tem", "stem", "diffraction")},
               split=fit["focal_spread_split"], ridge=ridge, tolerances=R.SCORE.TOL, allowed=R.ALLOWED,
               checks=dict(ridge=chk["cc_de"]["ridge"], max_abs_image_difference_same_D=chk["cc_de"]["max_abs_image_difference_same_D"],
                           cos=chk["visibility"]["cos_tem_change_Cc_vs_dE"], magcal_tem=chk["magcal_from_tem"]["magCal_tem"],
                           haadf_thickness=chk["haadf_thickness"]["max_rel_difference_5_vs_40nm"]),
               synthetic=syn, crossexam=cx)
    (RES / "court.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote results/court.json: {len(ridge)} points on the curve, {len(syn)} synthetic instruments, {len(cx)} cross-examinations")


if __name__ == "__main__":
    main()
