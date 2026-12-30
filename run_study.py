"""Run the inspection study and draw the figure: python3 run_study.py [--good 700 --each 100]"""
import argparse
import json
import pathlib

import numpy as np

from inspect2d.grr import gauge_rr, wilson
from inspect2d.measure import judge, measure
from inspect2d.part import DEFECTS, Spec, make_part
from inspect2d.scene import Setup, photograph

HERE = pathlib.Path(__file__).parent
SPEC = Spec()


def parts_study(n_good, n_each, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for kind in ["good"] * n_good + [d for d in DEFECTS for _ in range(n_each)]:
        part = make_part(rng, kind)
        rows.append((part, measure(photograph(part, rng))))
    return rows


def rates(rows, guard=0.0):
    good = [m for p, m in rows if p.is_good(SPEC)]
    bad = [(p.made_as, m) for p, m in rows if not p.is_good(SPEC)]
    out = {"false_rejects": sum(bool(judge(m, SPEC, guard)) for m in good), "good": len(good),
           "escapes": sum(not judge(m, SPEC, guard) for _, m in bad), "bad": len(bad), "by_kind": {}}
    for kind in DEFECTS:
        of = [m for k, m in bad if k == kind]
        out["by_kind"][kind] = [sum(not judge(m, SPEC, guard) for m in of), len(of)]
    return out


def gauge_study(method, seed=1, parts=10, repeats=3):
    """10 parts, 3 operators, 3 repeats. Operators differ in backlight level and focus."""
    operators = [Setup(light=0.95, blur=1.1), Setup(light=1.1, blur=1.5), Setup(light=1.35, blur=1.2)]
    rng = np.random.default_rng(seed)
    made = [make_part(rng) for _ in range(parts)]
    width, hole = np.zeros((parts, 3, repeats)), np.zeros((parts, 3, repeats))
    for i, p in enumerate(made):
        for j, op in enumerate(operators):
            for k in range(repeats):
                m = measure(photograph(p, rng, op), **method)
                width[i, j, k], hole[i, j, k] = m.width, m.holes[0]
    return {"width": gauge_rr(width, 2 * SPEC.size_tol), "hole": gauge_rr(hole, 2 * SPEC.hole_tol)}


def light_study(levels=(0.8, 1.0, 1.2, 1.4, 1.6, 2.0), seed=2, n=8):
    rng = np.random.default_rng(seed)
    part = make_part(rng)
    out = []
    for level in levels:
        e = {"fixed": [], "halfway": []}
        for _ in range(n):
            img = photograph(part, rng, Setup(light=level))
            for name, kw in (("fixed", dict(subpixel=False, level=128)), ("halfway", {})):
                e[name].append(np.mean(measure(img, **kw).holes - part.holes))
        out.append([level, float(np.mean(e["fixed"])), float(np.mean(e["halfway"]))])
    return out


def figure(path, light):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(11)
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.9), gridspec_kw={"width_ratios": [1.25, 1.25, 1.25, 1]})
    for a, kind in zip(ax, ("good", "nick", "slug in hole")):
        part = make_part(rng, kind)
        img = photograph(part, rng)
        why = judge(measure(img), SPEC)
        a.imshow(img, cmap="gray", vmin=0, vmax=255)
        a.set_title(("REJECT: " + "; ".join(why)) if why else "PASS", color="#c62828" if why else "#2e7d32", fontsize=12)
        a.set_axis_off()
    x = np.array(light)
    ax[3].axhline(0, color="#999", lw=0.8)
    ax[3].plot(x[:, 0], 1000 * x[:, 1], "o-", color="#bbbbbb", label="whole pixels, fixed threshold")
    ax[3].plot(x[:, 0], 1000 * x[:, 2], "o-", color="#1f77b4", label="sub-pixel, halfway level")
    ax[3].set_xlabel("backlight level (clips above 1.28)")
    ax[3].set_ylabel("hole diameter error (microns)")
    ax[3].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110, metadata={"Software": None})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--good", type=int, default=700)
    ap.add_argument("--each", type=int, default=100)
    a = ap.parse_args()
    rows = parts_study(a.good, a.each)
    base, out = rates(rows), []

    out += ["| Defect | Bad parts | Escapes |", "|---|---|---|"]
    for kind, (miss, n) in base["by_kind"].items():
        out.append(f"| {kind} | {n} | {miss} |")
    out += ["", "| Guard band (mm) | Escapes | Escape rate (95% interval) | False rejects | False reject rate (95% interval) |", "|---|---|---|---|---|"]
    sweep = {}
    for g in (0.0, 0.01, 0.02, 0.03, 0.05):
        r = sweep[g] = rates(rows, g)
        e, f = wilson(r["escapes"], r["bad"]), wilson(r["false_rejects"], r["good"])
        out.append(f"| {g:.2f} | {r['escapes']}/{r['bad']} | {r['escapes'] / r['bad']:.1%} ({e[0]:.1%} to {e[1]:.1%}) | "
                   f"{r['false_rejects']}/{r['good']} | {r['false_rejects'] / r['good']:.1%} ({f[0]:.1%} to {f[1]:.1%}) |")
    fresh = rates(parts_study(a.good, a.each, seed=100), 0.03)
    out += ["", f"Guard band 0.03 mm on new parts it was not chosen on: {fresh['escapes']}/{fresh['bad']} escapes, {fresh['false_rejects']}/{fresh['good']} false rejects"]
    methods = {"Whole pixels, fixed threshold": dict(subpixel=False, level=128), "Sub-pixel, halfway level": {}}
    grr = {k: gauge_study(v) for k, v in methods.items()}
    out += ["", "| Method | Feature | Repeatability (um) | Reproducibility (um) | Gauge R&R, % of tolerance |", "|---|---|---|---|---|"]
    for k, r in grr.items():
        for f in ("width", "hole"):
            v = r[f]
            out.append(f"| {k} | {f} | {1000 * v['repeatability']:.1f} | {1000 * v['reproducibility']:.1f} | {v['percent_tolerance']:.1f}% |")
    light = light_study()
    out += ["", "| Backlight level | Fixed threshold: hole error (um) | Halfway level: hole error (um) |", "|---|---|---|"]
    out += [f"| {l:.1f} | {1000 * x:+.0f} | {1000 * y:+.0f} |" for l, x, y in light]
    text = "\n".join(out)
    print(text)
    for d in ("results", "docs"):
        (HERE / d).mkdir(exist_ok=True)
    (HERE / "results" / "study.md").write_text(text + "\n")
    (HERE / "results" / "study.json").write_text(json.dumps({"sweep": sweep, "fresh_0.03": fresh, "gauge": grr, "light": light}, indent=1) + "\n")
    figure(HERE / "docs" / "inspection.png", light)


if __name__ == "__main__":
    main()
