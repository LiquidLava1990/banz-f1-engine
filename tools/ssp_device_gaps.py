"""Cross-check a Banz device_timeline HTML with Super Saiyan Probe.

Run with the SSP package on PYTHONPATH. This uses its interval reader only.
A gap in one sampled queue per operation is not proof of hardware idleness.
It does not constitute an SSP capture verdict or physical byte measurement.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from ssp.readers.bubbles import DeviceEvent, holes_of
from ssp.schema import Row


def analyze(view):
    scale = view["scale"]
    if not 19.5 < scale < 20.5:
        raise ValueError("uncalibrated device trace")
    events = []
    for seg, index, engine, lane, label, offset, length, *_ in view["rows"]:
        if offset < 0 or length < 0 or offset + length > view["span"]:
            raise ValueError("invalid operation bounds")
        start = round(offset * scale)
        end = round((offset + length) * scale)
        if end == start:
            continue
        row = Row(start, "banz", "kernel", label, "timestamp", device_us=(end-start)/1000,
                  extra={"segment": seg, "index": index})
        events.append(DeviceEvent(start, end, row, f"{engine}{lane}", str(seg), seg))
    events.sort(key=lambda e: (e.start, e.end))
    span = round(view["span"] * scale)
    busy, gaps = holes_of(events, 0, span)
    unmarked = sum(g.end - g.start for g in gaps)
    expected = sum(view["ms"][key] for key in ("inside", "between")) * 1e6
    # Two four-decimal ms totals and one rounding unit per gap.
    if not events or busy + unmarked != span or abs(expected - unmarked) > 101 + len(gaps):
        raise ValueError("SSP and Banz interval unions disagree")
    transitions = Counter()
    for gap in gaps:
        before = gap.before.row.name if gap.before else "start"
        after = gap.after.row.name if gap.after else "end"
        transitions[before, after] += gap.end - gap.start
    return len(events), busy, unmarked, gaps, transitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    args = parser.parse_args()
    html = args.timeline.read_text(encoding="utf8")
    data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
    if not data:
        raise ValueError("no trace views")
    for name, view in sorted(data.items()):
        count, busy, unmarked, gaps, top = analyze(view)
        print(name, "operations", count, "marked_ns", busy, "unmarked_ns", unmarked,
              "gaps", len(gaps), "max_ns", max((g.end-g.start for g in gaps), default=0))
        for (a, b), ns in top.most_common(3):
            print(" ", a, "->", b, ns, "ns total")


if __name__ == "__main__":
    main()
