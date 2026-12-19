"""Learn candidate rules from annotated Sim episodes. Raw logs never enter the packet."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import re

KINDS = {"design", "grasp", "interaction", "failure"}
SCOPE = ("task", "tool_family", "sim_version")
ACTIVE = {"candidate", "retained"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def name(value):
    require(
        isinstance(value, str) and value.strip(), f"Expected nonempty text: {value!r}"
    )
    return value


def facts(obj):
    require(isinstance(obj, dict), "Facts must be a JSON object")
    for key, value in obj.items():
        name(key)
        require(
            value is None or type(value) is bool, f"{key} requires true, false or null"
        )
    return obj


def applies(rule, observed):
    return all(observed.get(k) is v for k, v in rule["when"].items())


def scope_matches(scope, event):
    return all(event.get(k) == scope[k] for k in SCOPE)


def validate_rule(rule):
    fields = {
        "id",
        "kind",
        "when",
        "behavior",
        "effect",
        "guidance",
        "expected_effect",
        "failure_hint",
        "depends_on",
    }
    require(
        set(rule) == fields, f"Unexpected or missing rule fields: {set(rule) ^ fields}"
    )
    for k in fields - {"when", "depends_on"}:
        name(rule[k])
    require(rule["kind"] in KINDS, "Unknown rule kind")
    for label in (rule["id"], rule["behavior"], rule["effect"], *rule["when"]):
        require(re.fullmatch(r"[a-z][a-z0-9_]*", label), "Use snake_case identifiers")
    require(
        all(v is not None for v in facts(rule["when"]).values()), "Unknown precondition"
    )
    require(rule["behavior"] != rule["effect"], "Behavior cannot be its own effect")
    require(
        not {rule["behavior"], rule["effect"]}.intersection(rule["when"]),
        "Context must be observable before executing the behavior",
    )
    require(
        isinstance(rule["depends_on"], list) and rule["depends_on"],
        "Missing asset references",
    )
    for k in rule["depends_on"]:
        name(k)
    # A conservative check for common accidental copies of numeric Sim commands.
    # Production callers should also review their task-specific vocabulary.
    for k in ("guidance", "expected_effect", "failure_hint"):
        require(
            not re.search(r"\d|[\r\n]", rule[k]),
            f"Use qualitative single-line text in {k}",
        )


def extract(catalog, episodes, *, min_support=2, min_gap=0.1):
    """Screen human/agent-proposed hypotheses. Correlation alone never enables transfer."""
    require(
        type(min_support) is int and min_support > 0 and 0 <= min_gap <= 1,
        "Invalid screening",
    )
    scope = {k: name(catalog[k]) for k in SCOPE}
    data = list(episodes)
    ids = set()
    for ep in data:
        eid = name(ep["id"])
        require(eid not in ids, f"Duplicate episode: {eid}")
        ids.add(eid)
        require(scope_matches(scope, ep), f"Scope mismatch: {eid}")
        facts(ep["facts"])
        require(type(ep["success"]) is bool, "success must be boolean")
    rules = {}
    require(data and catalog["rules"], "No episodes or hypotheses")
    for raw in catalog["rules"]:
        rule = deepcopy(raw)
        validate_rule(rule)
        rid = rule["id"]
        require(rid not in rules, f"Duplicate rule: {rid}")
        groups = {True: [], False: []}
        for ep in data:
            obs = ep["facts"]
            behavior = obs.get(rule["behavior"])
            if applies(rule, obs) and behavior is not None:
                groups[behavior].append(ep)

        def summarize(rows):
            return {
                label: [r["id"] for r in rows if r["success"] == outcome]
                for label, outcome in (("success", True), ("failure", False))
            }

        evidence = {
            "present": summarize(groups[True]),
            "absent": summarize(groups[False]),
        }
        supported = min(map(len, groups.values())) >= min_support
        gap = None
        if supported:
            gap = len(evidence["present"]["success"]) / len(groups[True]) - len(
                evidence["absent"]["success"]
            ) / len(groups[False])
        key = json.dumps([scope, rule], sort_keys=True, ensure_ascii=False)
        rules[rid] = {
            "rule": rule,
            "revision": sha256(key.encode()).hexdigest(),
            "evidence": evidence,
            "observed_gap": gap,
            "status": "screened" if supported and gap >= min_gap else "insufficient",
        }
    return {
        "scope": scope,
        "rules": rules,
        "history": [],
        "episode_ids": sorted(ids),
        "screening": {"min_support": min_support, "min_gap": min_gap},
    }


def packet(memory, context, *, changed_parts=(), limit=None):
    """Return only qualitative advice applicable to this task, asset version and context."""
    require(
        scope_matches(memory["scope"], context),
        "Wrong task, tool family or Sim version",
    )
    observed = facts(context["facts"])
    changed = set(changed_parts)
    require(limit is None or type(limit) is int and limit >= 0, "Invalid limit")
    selected = []
    for item in memory["rules"].values():
        rule = item["rule"]
        if item["status"] not in ACTIVE or not applies(rule, observed):
            continue
        if changed.intersection(rule["depends_on"]):
            continue
        selected.append(item)
    selected.sort(
        key=lambda i: (-i["verification"]["advice"]["score"], i["rule"]["id"])
    )
    keys = (
        "id",
        "kind",
        "when",
        "behavior",
        "effect",
        "guidance",
        "expected_effect",
        "failure_hint",
    )
    return {
        "scope": dict(memory["scope"]),
        "reestimate_on_robot": [
            "grasp_pose",
            "tool_pose",
            "position",
            "motion_amplitude",
            "force",
        ],
        "advice": [
            {
                **{k: deepcopy(i["rule"][k]) for k in keys},
                "revision": i["revision"],
                "status": i["status"],
            }
            for i in selected[:limit]
        ],
    }


def render_prompt(bundle):
    lines = [
        "Treat the following tool-use hypotheses as optional advice.",
        "Determine grasp, pose, position, motion amplitude and force on the real robot.",
        "Do not override controller constraints. Skip advice if its conditions no longer hold.",
    ]
    for entry in bundle["advice"]:
        lines.append(
            f"[{entry['id']}] When {json.dumps(entry['when'], sort_keys=True)}: "
            f"{entry['guidance']} Expect: {entry['expected_effect']} "
            f"Check: {entry['failure_hint']}"
        )
    return "\n".join(lines)


def feedback(memory, events, *, disable_after=2):
    """Replay new real observations. A task-level failure is not a contradiction."""
    require(
        type(disable_after) is int and disable_after >= 2,
        "Need at least two contradictions",
    )
    result = deepcopy(memory)
    seen = {(e["episode_id"], e["rule_id"]) for e in result["history"]}
    for event in events:
        rid = name(event["rule_id"])
        key = (name(event["episode_id"]), rid)
        require(key not in seen, f"Duplicate feedback: {key}")
        require(scope_matches(result["scope"], event), "Feedback scope mismatch")
        require(rid in result["rules"], f"Unknown rule: {rid}")
        item = result["rules"][rid]
        require(item["revision"] == event["revision"], "Stale rule revision")
        require(
            item["status"] in ACTIVE | {"review"}, "Rule not active or under review"
        )
        rule = item["rule"]
        obs = facts(event["facts"])
        outcome = obs.get(rule["effect"])
        if not applies(rule, obs):
            verdict = "out_of_context"
        elif obs.get(rule["behavior"]) is not True:
            verdict = "not_established"
        elif outcome is None:
            verdict = "unknown"
        else:
            verdict = "supported" if outcome else "contradicted"
        seen.add(key)
        result["history"].append({**deepcopy(event), "verdict": verdict})
        counts = Counter(
            e["verdict"]
            for e in result["history"]
            if e["rule_id"] == rid and e["revision"] == item["revision"]
        )
        if verdict == "supported":
            item["status"] = "retained" if not counts["contradicted"] else "review"
        elif verdict == "contradicted":
            item["status"] = (
                "disabled" if counts["contradicted"] >= disable_after else "review"
            )
    return result


def revise(memory, verified, rule_id):
    """Replace one withdrawn rule with a fresh, validated version and retain the audit trail."""
    require(memory["scope"] == verified["scope"], "Version or task mismatch")
    require(
        memory["settings"] == verified["settings"]
        and memory["screening"] == verified["screening"],
        "Reverify with the original screening and rollout settings",
    )
    result = deepcopy(memory)
    old = result["rules"][rule_id]
    new = verified["rules"][rule_id]
    require(old["status"] in {"review", "disabled"}, "Rule is not awaiting revision")
    require(
        new["status"] == "candidate" and not verified["history"],
        "Verify the replacement first",
    )
    archive = result.setdefault("archive", {})
    require(
        old["revision"] != new["revision"] and new["revision"] not in archive,
        "Previously used revision",
    )
    archive[old["revision"]] = old
    result["rules"][rule_id] = deepcopy(new)
    result["episode_ids"] = sorted(
        set(memory["episode_ids"]) | set(verified["episode_ids"])
    )
    return result
