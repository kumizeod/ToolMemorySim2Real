"""Matched rollouts for physical interventions and agent-level ablations."""

from collections import defaultdict
from copy import deepcopy
from math import isfinite
from statistics import fmean, pstdev

from .memory import name, require, applies, facts, scope_matches


def check_case(case):
    name(case["environment"])
    require(type(case["seed"]) is int, "seed must be an integer")
    require(
        type(case["budget"]) is int and case["budget"] > 0, "Invalid exploration budget"
    )
    facts(case["facts"])


def run_pairs(memory, cases, rollout):
    """Call rollout(case, *, intervention, advice) on independently reset worlds.

    Physical arms request (behavior, bool); unavailable controls should fail or be
    marked infeasible. Agent arms see only the optional text, never the rule ID.
    """
    cases = list(cases)
    for case in cases:
        check_case(case)
        require(scope_matches(memory["scope"], case), "Wrong case scope")
    for rid, item in memory["rules"].items():
        if item["status"] != "screened":
            continue
        rule = item["rule"]
        for case in cases:
            if not applies(rule, case["facts"]):
                continue
            for mode in ("physical", "advice"):
                for enabled in (False, True):
                    intervention = (
                        (rule["behavior"], enabled) if mode == "physical" else None
                    )
                    guidance = None
                    if mode == "advice" and enabled:
                        guidance = {
                            k: deepcopy(rule[k])
                            for k in (
                                "when",
                                "guidance",
                                "expected_effect",
                                "failure_hint",
                            )
                        }
                    outcome = rollout(
                        deepcopy(case), intervention=intervention, advice=guidance
                    )
                    yield {
                        "rule_id": rid,
                        "revision": item["revision"],
                        "case": deepcopy(case),
                        "mode": mode,
                        "enabled": enabled,
                        "outcome": deepcopy(outcome),
                    }


def verify(memory, rows, *, min_envs=2, min_pairs=3, penalty=0.5, threshold=0.05):
    """Macro-average paired gains across environments, penalizing instability."""
    require(
        all(type(n) is int and n > 0 for n in (min_envs, min_pairs)),
        "Invalid sample minimum",
    )
    require(
        isfinite(penalty) and penalty >= 0 and isfinite(threshold) and threshold > 0,
        "Invalid penalty or threshold",
    )
    require(
        not memory["history"]
        and not any("verification" in i for i in memory["rules"].values()),
        "Verify a fresh extraction; never overwrite feedback or completed experiments",
    )
    result = deepcopy(memory)
    result["settings"] = dict(
        min_envs=min_envs, min_pairs=min_pairs, penalty=penalty, threshold=threshold
    )
    pairs = defaultdict(dict)
    cases = {}
    environments = defaultdict(set)
    for row in rows:
        rid, mode, enabled = row["rule_id"], row["mode"], row["enabled"]
        item = result["rules"].get(rid)
        require(
            item and item["status"] == "screened", f"Unknown or unscreened rule: {rid}"
        )
        require(item["revision"] == row["revision"], "Stale verification revision")
        require(mode in ("physical", "advice") and type(enabled) is bool, "Unknown arm")
        case, outcome = row["case"], row["outcome"]
        check_case(case)
        require(
            scope_matches(result["scope"], case)
            and applies(item["rule"], case["facts"]),
            "Case does not match the rule",
        )
        key = (rid, case["environment"], case["seed"])
        environments[rid].add(case["environment"])
        require(cases.setdefault(key, case) == case, f"Unmatched case or budget: {key}")
        arm = (mode, enabled)
        require(arm not in pairs[key], f"Duplicate arm: {key} {arm}")
        require(
            type(outcome["success"]) is bool and type(outcome["feasible"]) is bool,
            "Rollout must report boolean success and feasibility",
        )
        if mode == "physical" and outcome["feasible"]:
            require(
                outcome["established"] is enabled,
                "Intervention did not set the requested behavior; mark it infeasible",
            )
        pairs[key][arm] = outcome

    samples = defaultdict(lambda: defaultdict(list))
    excluded = defaultdict(int)
    for (rid, env, seed), arms in pairs.items():
        require(len(arms) == 4, f"Incomplete matched set: {rid}/{env}/{seed}")
        # Never treat an infeasible motion as evidence that the behavior helps.
        if any(not out["feasible"] for out in arms.values()):
            excluded[rid] += 1
            continue
        gains = {
            m: int(arms[m, True]["success"]) - int(arms[m, False]["success"])
            for m in ("physical", "advice")
        }
        samples[rid][env].append(gains)

    for rid, item in result["rules"].items():
        if item["status"] != "screened":
            continue
        envs = samples[rid]
        counts = {e: len(envs[e]) for e in sorted(environments[rid])}
        report = {"counts": counts, "excluded": excluded[rid]}
        item["verification"] = report
        if len(counts) < min_envs or min(counts.values()) < min_pairs:
            item["status"] = "inconclusive"
            continue
        for mode in ("physical", "advice"):
            gains = {e: fmean(x[mode] for x in v) for e, v in envs.items()}
            mean, std = fmean(gains.values()), pstdev(gains.values())
            report[mode] = {
                "by_environment": gains,
                "mean": mean,
                "std": std,
                "score": mean - penalty * std,
            }
        passed = all(
            report[m]["score"] >= threshold
            and min(report[m]["by_environment"].values()) >= 0
            for m in ("physical", "advice")
        )
        item["status"] = "candidate" if passed else "rejected"
    return result
