#!/usr/bin/env python3
"""How long our own processes really take, from the runs the systemd journal already holds. README.md tells how to add one.

  times.py [--since DATE]              each process and version: runs, median, range and stages
  times.py truth TASK.toml BENCH.py    give the newest medians to the time awareness bench as the real times
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import tomllib
from pathlib import Path

PROCESSES = tomllib.loads((Path(__file__).parent / "processes.toml").read_text())
STAGE = "process-stage"


def journal(since):
    fields = "MESSAGE,USER_UNIT,RUN,SYSLOG_IDENTIFIER"
    command = ["journalctl", "--user", "--no-pager", "-o", "json", f"--output-fields={fields}", "--since", since]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as reader:
        for line in reader.stdout:
            entry = json.loads(line)
            if isinstance(entry.get("MESSAGE"), str):
                yield int(entry["__REALTIME_TIMESTAMP"]) / 1e6, entry


def runs(entries):
    """Every run that ended by itself: a scope holds one, without its wait in the queue."""
    alive = {}
    for at, entry in entries:
        text = entry["MESSAGE"]
        if entry.get("SYSLOG_IDENTIFIER") == STAGE:
            if run := alive.get(entry.get("RUN")):
                run["marks"].append((at, text.strip()))
                # The journal says nothing about the end of a scope that used little processor time.
                if text.strip() == "done":
                    yield alive.pop(entry["RUN"]) | {"seconds": at - run["start"]}
            continue
        unit = entry.get("USER_UNIT", "")
        if not unit.endswith(".scope"):
            continue
        if text.startswith("Started "):
            name = next((name for name, about in PROCESSES.items() if re.search(about["command"], text)), None)
            if name:
                alive[unit] = {"process": name, "start": at, "marks": []}
        elif unit in alive:
            run = alive.pop(unit)
            # A run that somebody stopped tells nothing about how long it takes.
            if not text.startswith(("Stopping", "Stopped")):
                yield run | {"seconds": at - run["start"]}


def group(found):
    """{process: {version: runs}}, versions in the order of their first run."""
    out = {}
    for run in found:
        marks = run["marks"]
        version = marks[0][1].removeprefix("start ") if marks and marks[0][1].startswith("start ") else "no marks"
        # A run with marks says itself that it reached its end.
        if version != "no marks" and marks[-1][1] != "done":
            continue
        ends = [at for at, _ in marks[1:]] + [run["start"] + run["seconds"]]
        run["stages"] = {name: end - at for (at, name), end in zip(marks[1:], ends[1:]) if name != "done"}
        if version != "no marks":
            run["stages"] = {"start": ends[0] - run["start"]} | run["stages"]
        out.setdefault(run["process"], {}).setdefault(version, []).append(run)
    for versions in out.values():
        for version, some in versions.items():
            # The others broke off early: without marks, only their length shows it.
            middle = statistics.median(run["seconds"] for run in some)
            versions[version] = [run for run in some if version != "no marks" or run["seconds"] > middle / 3]
    return out


def show(found):
    for process, versions in found.items():
        print(f"\n{process}: {PROCESSES[process]['what']}")
        for version, some in versions.items():
            took = [run["seconds"] for run in some]
            print(f"  {version}: {statistics.median(took):.0f} s, {min(took):.0f} to {max(took):.0f} in {len(took)} runs")
            for stage in some[-1]["stages"]:
                print(f"    {stage}: {statistics.median(run['stages'].get(stage, 0) for run in some):.1f} s")


def truth(found, task, bench):
    for question in tomllib.loads(Path(task).read_text())["questions"]:
        if (process := question.get("process")) not in found:
            print(f"{question['id']}: no run to take it from; record it by hand")
            continue
        version, some = list(found[process].items())[-1]
        value = statistics.median(run["seconds"] for run in some)
        note = f"median of {len(some)} runs of {version}"
        subprocess.run([sys.executable, bench, "truth", task, question["id"], f"{value:.1f}", "s", note], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--since", default="30 days ago")
    parser.add_argument("truth", nargs="*", metavar="truth TASK.toml BENCH.py")
    args = parser.parse_args()
    found = group(runs(journal(args.since)))
    if not args.truth:
        show(found)
    elif args.truth[0] == "truth" and len(args.truth) == 3:
        truth(found, *args.truth[1:])
    else:
        parser.error("say truth, the task's file and the bench's bench.py")


if __name__ == "__main__":
    main()
