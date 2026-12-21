"""Align BANZ_TRACE_AR_ARRIVALS host timestamps across ranks by decode step."""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from statistics import mean


def windows(lines, calls, *, timeline=False):
    """Optionally return intervals between successive all-rank milestones in us.

    Each entry holds time up to the last ready rank, time from there to
    the last completion, and the spread of ready times. The spread overlaps
    the first interval and must not be added to it. Step boundaries include
    host and output work. The final step's output falls outside the trace.
    """
    samples = {}
    for line in lines:
        if line.startswith("BANZ_AR_US "):
            _, rank, step, slot, *fields = line.split()
            key = int(step), int(slot), int(rank)
            if key in samples:
                raise ValueError(f"duplicate sample {key}")
            values = tuple(map(float, fields))
            start, ready, released, end, second = values
            if not (all(map(math.isfinite, values)) and 0 <= start <= ready <= released <= end
                    and 0 <= second <= end - released + 0.002):
                raise ValueError(f"invalid timestamps {key}")
            samples[key] = values
        elif line.startswith("BANZ_BENCH_JSON "):
            info = json.loads(line.split(" ", 1)[1])
            ranks, steps = info["tp"], info["steps"]
            count = steps * calls
            if min(ranks, steps, calls) <= 0 or info["ar_calls"] != count or len(samples) != ranks * count:
                raise ValueError("incomplete all-reduce window")
            last = [0.0] * ranks
            groups = defaultdict(list)
            intervals = defaultdict(list)
            previous_end = 0.0
            for step in range(steps):
                for slot in range(calls):
                    rows = [samples[step, slot, rank] for rank in range(ranks)]
                    latest = max(row[1] for row in rows)
                    if timeline:
                        end = max(row[3] for row in rows)
                        intervals[slot].append((latest - previous_end, end - latest,
                                                latest - min(row[1] for row in rows)))
                        previous_end = end
                    for rank, (start, ready, released, end, second) in enumerate(rows):
                        if start < last[rank] or released < latest:
                            raise ValueError("rank clocks or collective order disagree")
                        groups[slot, rank].append((
                            start - last[rank], ready - start, latest - ready,
                            released - latest, second, end - start, float(ready == latest)))
                        last[rank] = end
            wait = sum(sum(row[2:5]) for slot in range(calls)
                       for row in groups[slot, 0]) / count
            if abs(wait - info["ar_bar1_us"]) > 0.003:
                raise ValueError("rank 0 wait differs from runner")
            yield (info, groups, intervals) if timeline else (info, groups)
            samples = {}
    if samples:
        raise ValueError("missing benchmark footer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=argparse.FileType("r"))
    parser.add_argument("--calls", type=int, required=True, help="all-reduces per step")
    parser.add_argument("--timeline", action="store_true",
                        help="output non-overlapping all-rank intervals per slot")
    args = parser.parse_args()
    out = csv.writer(sys.stdout, lineterminator="\n")
    if args.timeline:
        out.writerow(("tag", "batch", "slot", "to_ready_us", "after_ready_us", "ready_spread_us"))
    else:
        out.writerow(("tag", "batch", "slot", "rank", "gap_us", "input_us", "early_us",
                      "release_us", "second_wait_us", "total_us", "last_fraction"))
    seen = False
    for info, groups, *extra in windows(args.log, args.calls, timeline=args.timeline):
        seen = True
        if args.timeline:
            for slot, rows in sorted(extra[0].items()):
                out.writerow((info["tag"], info["batch"], slot,
                              *(round(mean(col), 4) for col in zip(*rows))))
            continue
        for (slot, rank), rows in sorted(groups.items()):
            out.writerow((info["tag"], info["batch"], slot, rank,
                          *(round(mean(col), 4) for col in zip(*rows))))
    if not seen:
        parser.error("no trace windows")


if __name__ == "__main__":
    main()
