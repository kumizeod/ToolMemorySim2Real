import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from toolmemory import extract, feedback, packet, render_prompt, verify, run_pairs
from toolmemory.demo import fixtures, rollout
from toolmemory.proposal import proposal_request, import_proposal
from toolmemory.cli import main
from toolmemory.memory import revise


class TransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads(
            (Path(__file__).parents[1] / "examples/hook.json").read_text()
        )
        cls.context, cls.episodes, cls.cases = fixtures(cls.catalog)
        cls.draft = extract(cls.catalog, cls.episodes)
        cls.trials = list(run_pairs(cls.draft, cls.cases, rollout))
        cls.verified = verify(cls.draft, cls.trials)

    def event(self, i, behavior, effect):
        return {
            **self.context,
            "episode_id": str(i),
            "rule_id": "engage",
            "revision": self.verified["rules"]["engage"]["revision"],
            "facts": {
                "lip_accessible": True,
                "hook_behind_lip": behavior,
                "tray_follows": effect,
            },
        }

    def test_confounded_grasp_is_filtered(self):
        self.assertGreater(self.draft["rules"]["rear_grasp"]["observed_gap"], 0.8)
        self.assertFalse(packet(self.draft, self.context)["advice"])
        pkt = packet(self.verified, self.context)
        self.assertEqual([r["id"] for r in pkt["advice"]], ["engage"])
        self.assertNotIn("sim-0", render_prompt(pkt))
        self.assertNotIn("observed_gap", json.dumps(pkt))

    def test_physical_importance_is_not_advice_utility(self):
        def expert(case, *, intervention, advice):
            if intervention:
                return rollout(case, intervention=intervention, advice=advice)
            return {"success": True, "feasible": True}

        m = verify(self.draft, run_pairs(self.draft, self.cases, expert))
        self.assertEqual(m["rules"]["engage"]["status"], "rejected")

    def test_missing_context_or_changed_asset(self):
        for obs in ({}, {"lip_accessible": None}, {"lip_accessible": False}):
            self.assertFalse(
                packet(self.verified, {**self.context, "facts": obs})["advice"]
            )
        self.assertFalse(
            packet(self.verified, self.context, changed_parts=["rail"])["advice"]
        )
        with self.assertRaises(ValueError):
            packet(self.verified, {**self.context, "sim_version": "v2"})

    def test_incomplete_duplicated_and_stale_rollouts_rejected(self):
        for trials in [
            self.trials[1:],
            self.trials + self.trials[:1],
            [dict(self.trials[0], revision="old")],
            [
                self.trials[0],
                dict(self.trials[1], case=dict(self.trials[1]["case"], budget=9)),
            ],
        ]:
            with self.assertRaises(ValueError):
                verify(self.draft, trials)

    def test_never_drop_a_whole_infeasible_environment(self):
        rows = deepcopy(self.trials)
        for row in rows:
            if row["case"]["environment"] == "narrow":
                row["outcome"]["feasible"] = False
        self.assertEqual(
            verify(self.draft, rows)["rules"]["engage"]["status"], "inconclusive"
        )

    def test_feedback_only_when_behavior_established(self):
        m = feedback(
            self.verified,
            [
                self.event(1, False, False),
                self.event(2, None, False),
                self.event(3, True, None),
                self.event(4, True, True),
            ],
        )
        self.assertEqual(
            [e["verdict"] for e in m["history"]],
            ["not_established", "not_established", "unknown", "supported"],
        )
        self.assertEqual(m["rules"]["engage"]["status"], "retained")
        self.assertEqual(self.verified["history"], [])
        m = feedback(m, [self.event(5, True, False)])
        self.assertEqual(m["rules"]["engage"]["status"], "review")
        self.assertFalse(packet(m, self.context)["advice"])
        with self.assertRaises(ValueError):
            feedback(m, [self.event(5, True, False)])
        with self.assertRaises(ValueError):
            feedback(m, [dict(self.event(6, True, False), revision="stale")])
        m = feedback(m, [self.event(6, True, False)])
        self.assertEqual(m["rules"]["engage"]["status"], "disabled")

    def test_revision_requires_new_trials_and_keeps_old_evidence(self):
        m = feedback(self.verified, [self.event(1, True, False)])
        cat = deepcopy(self.catalog)
        cat["rules"][0]["guidance"] = (
            "Ensure the hook is behind the tray lip and check engagement."
        )
        draft = extract(cat, self.episodes)
        with self.assertRaises(ValueError):
            verify(draft, self.trials)
        with self.assertRaises(ValueError):
            revise(m, self.verified, "engage")
        fresh = verify(draft, run_pairs(draft, self.cases, rollout))
        result = revise(m, fresh, "engage")
        self.assertEqual(len(result["archive"]), 1)
        with self.assertRaises(ValueError):
            feedback(result, [self.event(2, True, True)])
        new_event = dict(
            self.event(2, True, True), revision=fresh["rules"]["engage"]["revision"]
        )
        result = feedback(result, [new_event])
        self.assertEqual(result["rules"]["engage"]["status"], "retained")
        self.assertEqual(len(result["history"]), 2)

    def test_missing_facts_and_duplicate_ids(self):
        eps = [dict(e, facts={"lip_accessible": True}) for e in self.episodes]
        self.assertEqual(
            extract(self.catalog, eps)["rules"]["engage"]["status"], "insufficient"
        )
        with self.assertRaises(ValueError):
            extract(self.catalog, eps + [eps[0]])
        with self.assertRaises(ValueError):
            extract(self.catalog, [dict(eps[0], success="False")])

    def test_block_parameter_copy(self):
        cat = deepcopy(self.catalog)
        cat["rules"][0]["guidance"] = "Set the wrist to 30 degrees"
        with self.assertRaises(ValueError):
            extract(cat, self.episodes)

    def test_proposer_cannot_change_labels_or_leak_notes(self):
        records = [dict(e, notes="move x=0.125") for e in self.episodes]
        request = proposal_request(records)
        self.assertEqual(len(request["records"]), len(records))
        proposal = {
            "rules": self.catalog["rules"],
            "annotations": [
                {"id": r["id"], "facts": r["facts"]} for r in reversed(records)
            ],
        }
        draft = extract(*import_proposal(records, proposal))
        self.assertEqual(draft, self.draft)
        self.assertNotIn("0.125", json.dumps(draft))
        proposal["annotations"][0]["success"] = True
        with self.assertRaises(ValueError):
            import_proposal(records, proposal)

    def test_cli_prompt(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            for key, obj in [("m", self.verified), ("ctx", self.context)]:
                (folder / key).write_text(json.dumps(obj))
            main(
                [
                    "export",
                    str(folder / "m"),
                    str(folder / "ctx"),
                    "--prompt",
                    "-o",
                    str(folder / "out"),
                ]
            )
            self.assertIn("behind the tray lip", (folder / "out").read_text())
