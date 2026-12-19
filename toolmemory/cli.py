"""File-based interface. Each command writes a new JSON snapshot or text packet."""

import argparse
import json
from pathlib import Path
import sys

from .memory import extract, packet, render_prompt, feedback, revise
from .verification import verify
from .proposal import proposal_request, import_proposal


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def lines(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="toolmemory")
    commands = parser.add_subparsers(dest="command", required=True)
    update = commands.add_parser("revise", help="Install one reverified rule")
    update.add_argument("memory")
    update.add_argument("verified")
    update.add_argument("rule_id")
    update.add_argument("-o", "--output")
    request = commands.add_parser(
        "request", help="Prepare an offline RAX extraction work item"
    )
    request.add_argument("records")
    request.add_argument("-o", "--output")
    proposal = commands.add_parser(
        "propose", help="Screen annotated hypotheses returned by RAX"
    )
    proposal.add_argument("records")
    proposal.add_argument("response")
    proposal.add_argument("-o", "--output")
    for cmd, first, second in [
        ("extract", "catalog", "episodes"),
        ("verify", "memory", "rollouts"),
        ("export", "memory", "context"),
        ("feedback", "memory", "events"),
    ]:
        p = commands.add_parser(cmd)
        p.add_argument(first)
        p.add_argument(second)
        p.add_argument("-o", "--output", help="Write a new file instead of stdout")
        if cmd == "verify":
            p.add_argument("--min-envs", type=int, default=2)
            p.add_argument("--min-pairs", type=int, default=3)
            p.add_argument("--penalty", type=float, default=0.5)
            p.add_argument("--threshold", type=float, default=0.05)
        elif cmd == "export":
            p.add_argument("--changed-part", action="append", default=[])
            p.add_argument("--limit", type=int)
            p.add_argument("--prompt", action="store_true")
        elif cmd == "extract":
            p.add_argument("--min-support", type=int, default=2)
            p.add_argument("--min-gap", type=float, default=0.1)
        else:
            p.add_argument("--disable-after", type=int, default=2)
    a = parser.parse_args(argv)
    try:
        if a.command == "revise":
            out = revise(read(a.memory), read(a.verified), a.rule_id)
        elif a.command == "request":
            out = proposal_request(list(lines(a.records)))
        elif a.command == "propose":
            out = extract(*import_proposal(list(lines(a.records)), read(a.response)))
        elif a.command == "extract":
            out = extract(
                read(a.catalog),
                lines(a.episodes),
                min_support=a.min_support,
                min_gap=a.min_gap,
            )
        elif a.command == "verify":
            out = verify(
                read(a.memory),
                lines(a.rollouts),
                min_envs=a.min_envs,
                min_pairs=a.min_pairs,
                penalty=a.penalty,
                threshold=a.threshold,
            )
        elif a.command == "feedback":
            out = feedback(
                read(a.memory), lines(a.events), disable_after=a.disable_after
            )
        else:
            out = packet(
                read(a.memory),
                read(a.context),
                changed_parts=a.changed_part,
                limit=a.limit,
            )
            if a.prompt:
                out = render_prompt(out)
        text = (
            out
            if isinstance(out, str)
            else json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False)
        )
        if a.output:
            with Path(a.output).open("x", encoding="utf-8") as f:
                f.write(text + "\n")
        else:
            print(text)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    sys.exit(main())
