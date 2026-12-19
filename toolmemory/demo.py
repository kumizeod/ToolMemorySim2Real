"""A deterministic toy geometry model, with synthetic observations only.

Run from the checkout: python -m toolmemory.demo --out runs/hook
"""

import argparse
import json
from pathlib import Path
from random import Random

from .memory import SCOPE, extract, feedback, packet, render_prompt
from .verification import run_pairs, verify


def scene(seed, gap):
    rng = Random(seed)
    return {
        "seed": seed,
        "clearance": gap,
        "lip": rng.uniform(0.2, 0.4),
        "drag": rng.uniform(0.1, 0.65),
        "intent": rng.random(),
    }


def simulate(world, behind, rear):
    """One-dimensional overlap and breakaway test in arbitrary units."""
    rng = Random(world["seed"] + 10000)
    tip = world["lip"] + (0.12 if behind else -0.12) + rng.uniform(-0.06, 0.06)
    thickness = rng.uniform(0.04, 0.14)
    engaged = tip > world["lip"] and thickness <= world["clearance"]
    available_pull = rng.uniform(0.4, 0.8)
    follows = engaged and available_pull > world["drag"]
    travel = max(0, 0.8 - (tip - world["lip"])) if follows else 0
    return {
        "hook_behind_lip": engaged,
        "held_at_rear": rear,
        "tray_follows": follows,
    }, travel >= 0.5


def rollout(case, *, intervention, advice):
    # Fixed synthetic one-attempt policy. A real adapter would pass advice to
    # RAX, reset its memory and world, and measure the result independently.
    world = scene(case["seed"], case["gap"])
    intent = world["intent"]
    behavior = {"hook_behind_lip": intent > 0.55, "held_at_rear": intent > 0.55}
    if intervention:
        behavior[intervention[0]] = intervention[1]
    elif advice:
        if "behind the tray lip" in advice["guidance"]:
            behavior["hook_behind_lip"] = True
        elif "rear of the handle" in advice["guidance"]:
            behavior["held_at_rear"] = True
    obs, success = simulate(
        world, behavior["hook_behind_lip"], behavior["held_at_rear"]
    )
    feasible = not intervention or obs[intervention[0]] == intervention[1]
    return {
        "feasible": feasible,
        "success": success,
        "established": obs[intervention[0]] if intervention else None,
    }


def fixtures(catalog):
    scope = {k: catalog[k] for k in SCOPE}
    context = {**scope, "facts": {"lip_accessible": True}}
    episodes = []
    for seed in range(100):
        world = scene(seed, 0.13)
        # One exploration routine happens to do both. Only contact matters.
        intent = world["intent"] > 0.55
        obs, success = simulate(world, intent, intent)
        episodes.append(
            {
                **scope,
                "id": f"sim-{seed}",
                "facts": {**context["facts"], **obs},
                "success": success,
            }
        )
    cases = [
        {**context, "environment": env, "seed": seed, "budget": 1, "gap": gap}
        for env, gap in [("wide", 0.16), ("narrow", 0.11), ("medium", 0.13)]
        for seed in range(1000, 1040)
    ]
    return context, episodes, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=Path("examples/hook.json"))
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text(encoding="utf8"))
    context, episodes, cases = fixtures(catalog)
    draft = extract(catalog, episodes)
    trials = list(run_pairs(draft, cases, rollout))
    memory = verify(draft, trials)
    bundle = packet(memory, context)
    rule = memory["rules"]["engage"]
    events = [
        {
            **memory["scope"],
            "episode_id": f"mock-{idx}",
            "rule_id": "engage",
            "revision": rule["revision"],
            "facts": {
                **context["facts"],
                "hook_behind_lip": contact,
                "tray_follows": effect,
            },
        }
        for idx, (contact, effect) in enumerate([(False, False), (True, True)])
    ]
    updated = feedback(memory, events)
    args.out.mkdir(parents=True, exist_ok=False)
    for key, obj in dict(
        context=context, draft=draft, verified=memory, packet=bundle, updated=updated
    ).items():
        (args.out / f"{key}.json").write_text(
            json.dumps(obj, indent=2) + "\n", encoding="utf8"
        )
    for key, rows in dict(
        episodes=episodes, trials=trials, mock_feedback=events
    ).items():
        (args.out / f"{key}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf8"
        )
    (args.out / "rax.txt").write_text(render_prompt(bundle) + "\n", encoding="utf8")
    print("Synthetic fixture only. No robot or RAX was run.")
    for rid, item in memory["rules"].items():
        report = item["verification"]
        print(
            f"{rid}: observed gap {item['observed_gap']:.3f}, "
            f"physical {report['physical']['score']:.3f}, advice {report['advice']['score']:.3f}"
            f" => {item['status']}"
        )
    print("Mock feedback:", [e["verdict"] for e in updated["history"]])
    print("Prompt:", args.out / "rax.txt")


if __name__ == "__main__":
    main()
