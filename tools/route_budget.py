"""Recompute conditional useful-read budgets from measured top-8 routing.

Use with R9 ROUTE_SAMPLE logs. Fixed tensors follow ASTRA_90PCT_AUDIT.md
with the Qwen BF16 output head correction. These are not HBM counters.
"""
import argparse
import csv
import gzip
import math
from collections import Counter
from statistics import mean


def _verify_ids(records, selected, groups, batch, layers, experts, widths):
    """Recount rank zero in layer order, independently of the device summary."""
    if not groups:
        raise ValueError("verification needs ROUTE_GROUPS")
    multiplicities = Counter()
    for step, rank in selected:
        if rank:
            continue  # Other ranks already matched both rank-zero summaries.
        digest = 14695981039346656037
        counts = []
        for layer in range(layers):
            ids = records.get((step, layer))
            if ids is None or len(ids) != batch*8 or min(ids) < 0 or max(ids) >= experts:
                raise ValueError(f"missing or invalid IDs at step {step}, layer {layer}")
            if any(len(set(ids[i:i+8])) != 8 for i in range(0, len(ids), 8)):
                raise ValueError(f"duplicate expert in top eight at step {step}, layer {layer}")
            for expert in ids:
                digest = ((digest ^ expert)*1099511628211) & ((1 << 64)-1)
            counts.extend(Counter(ids).values())
        sample = (len(counts), sum(n//2 for n in counts), digest)
        passes = tuple(sum((n+w-1)//w for n in counts) for w in widths)
        if selected[step, 0] != sample or groups[step, 0] != (*passes, digest):
            raise ValueError(f"route recount mismatch at step {step}")
        multiplicities.update(counts)
    return multiplicities


def summarize(lines, model, batch, steps, warmup, *, step_ms=None, stream_gbps=2287,
              verify_ids=False):
    if model not in ("qwen4", "glm53") or not 1 <= batch <= 64 or steps <= 0 or warmup < 0:
        raise ValueError("invalid route budget workload")
    if not math.isfinite(stream_gbps) or not 0 < stream_gbps <= 2450:
        raise ValueError("stream reference must be in (0, 2450] GB/s per card")
    qwen = model == "qwen4"
    layers, experts, ranks = (40, 256, 1) if qwen else (42, 288, 4)
    selected, groups, records = {}, {}, {}
    widths = (3, 4, 8, 16)
    assignments = layers*batch*8
    for row in csv.reader(lines):
        if not row:
            continue
        if verify_ids and row[0] == "ROUTE_IDS":
            rows, step, layer = map(int, row[1:4])
            if rows == batch and warmup < step <= warmup + steps:
                if not 0 <= layer < layers or (step, layer) in records:
                    raise ValueError(f"unexpected layer record at step {step}, layer {layer}")
                records[step, layer] = tuple(map(int, row[4:]))
            continue
        if row[0] == "ROUTE_ERROR":
            raise ValueError(f"invalid route sample {row}")
        if row[0] == "ROUTE_GROUPS":
            rank, rows, step, g3, g4, g8, g16, digest = map(int, row[1:])
            if rows == batch and warmup < step <= warmup + steps:
                if (step, rank) in groups:
                    raise ValueError(f"repeated group sample {row}")
                groups[step, rank] = (g3, g4, g8, g16, digest)
            continue
        if row[0] != "ROUTE_SAMPLE":
            continue
        rank, rows, step, depth, unique, pairs, digest = map(int, row[1:])
        if rows != batch or not warmup < step <= warmup + steps:
            continue
        # Each expert with multiplicity n contributes floor(n/2) pairs.
        # Unpaired routes are exactly the experts with odd multiplicity.
        odd = assignments - 2*pairs
        if not (0 <= rank < ranks and depth == layers and
                layers*8 <= unique <= layers*min(experts, rows*8) and
                0 <= odd <= unique and unique-odd <= pairs <= unique*(rows//2) and
                0 <= digest < 2**64):
            raise ValueError(f"bad geometry or counts {row}")
        key = step, rank
        if key in selected:
            raise ValueError(f"repeated sample {key}")
        selected[key] = unique, pairs, digest
    if len(selected) != steps*ranks:
        raise ValueError(f"expected {steps*ranks} rank samples, found {len(selected)}")
    if groups and groups.keys() != selected.keys():
        raise ValueError("incomplete group coverage")
    for step in range(warmup+1, warmup+steps+1):
        if len({selected[step, r] for r in range(ranks)}) != 1:
            raise ValueError(f"rank divergence at step {step}")
        if groups:
            if len({groups[step, r] for r in range(ranks)}) != 1:
                raise ValueError(f"group divergence at step {step}")
            unique, pairs, digest = selected[step, 0]
            counts = groups[step, 0]
            if digest != counts[-1]:
                raise ValueError(f"group hash mismatch at step {step}")
            previous = assignments-pairs
            for width, count in zip(widths, counts):
                if not unique <= count <= previous or count*width < assignments or (
                        width >= batch and count != unique):
                    raise ValueError(f"invalid width {width} at step {step}")
                previous = count
    multiplicities = (_verify_ids(records, selected, groups, batch, layers, experts, widths)
                      if verify_ids else None)
    ids = mean(x[0] for x in selected.values())
    # Per-rank HC, other fixed, shared and output head inventory (Astra B).
    # Keep original useful weight bytes even when a stage expands FP8 to BF16.
    fixed = sum((686047232, 2652382208, 251822080, 1017118720) if qwen else
                (70788600, 3046665600, 264305664, 317194240))
    payload = (2048 if qwen else 4096)*512*3
    state = batch*(60 if qwen else 34)*2**20
    # Average context for two seed steps or 64 prompt tokens plus three warmups.
    context = (0 if qwen else 64)+warmup+(steps+1)/2
    kv = batch*context*(5280 if qwen else 2904)
    experts_gb = ids*payload/1e9
    useful = (fixed + ids*payload + state + kv)/1e9
    # Scenario only. A per-route implementation can issue repeated loads.
    # Cache hits or on-chip grouping can prevent them from reaching HBM.
    repeated = (layers*batch*8-ids)*payload/1e9
    per_route_bus = useful + repeated + state/1e9
    pairs = mean(x[1] for x in selected.values())
    pair_saving = pairs*payload/1e9
    # Each selected expert has equally sized gate, up and down matrices.
    # A kernel pairing just the down projection cannot save gate/up reads.
    # Pairs split by worker boundaries may not be available to that kernel.
    down_pair_max = pair_saving/3
    # A fused gate/up dispatch shares two matrices. Down still runs once
    # per route. These bounds assume all eligible pairs fit inside a box.
    gu_pair_max = 2*down_pair_max
    result = dict(ids_per_layer=ids/layers, useful_GB=useful, state_write_GB=state/1e9,
                fixed_GB=fixed/1e9, expert_GB=experts_gb, kv_GB=kv/1e9,
                pair_saving_GB=pair_saving,
                gu_pair_max_GB=gu_pair_max,
                gu_pair_stream_ms=gu_pair_max*1000/stream_gbps,
                gu_pair_ceiling_pct=100*useful/(per_route_bus-gu_pair_max),
                gu_full_reuse_ceiling_pct=100*useful/(per_route_bus-2*repeated/3),
                down_pair_max_GB=down_pair_max,
                down_pair_stream_ms=down_pair_max*1000/stream_gbps,
                down_pair_ceiling_pct=100*useful/(per_route_bus-down_pair_max),
                down_full_reuse_ceiling_pct=100*useful/(per_route_bus-repeated/3),
                paired_ceiling_pct=100*useful/(per_route_bus-pair_saving),
                peak_mixed_floor_ms=(useful+state/1e9)/2.450,
                target70_ms=useful/1.715, target90_ms=useful/2.205,
                per_route_extra_GB=repeated,
                per_route_ceiling_pct=100*useful/per_route_bus,
                per_route_excess70_GB=max(0,per_route_bus-useful/0.70),
                per_route_excess90_GB=max(0,per_route_bus-useful/0.90),
                read_ceiling_pct=100*useful/(useful+state/1e9))
    # Hold useful bytes fixed. Estimate how much repeated traffic the target
    # permits after one state rewrite, first at peak and then at the measured
    # stream reference. Negative slack is a deficit even with perfect reuse.
    mixed = useful + state/1e9
    stream = stream_gbps / 1000
    result.update(stream_GBps=stream_gbps, stream_mixed_ms=mixed/stream,
                  stream_useful_ceiling_pct=100*useful*stream/(2.450*mixed))
    scenarios = [(1, repeated), (2, repeated-pair_saving)]
    if groups:
        for i, width in enumerate(widths):
            passes = mean(x[i] for x in groups.values())
            extra = (passes-ids)*payload/1e9
            scenarios.append((width, extra))
            result[f"group{width}_extra_GB"] = extra
            result[f"group{width}_ceiling_pct"] = 100*useful/(useful+state/1e9+extra)
    if multiplicities:
        # The summary samples only a few group widths. Raw IDs let us test
        # every width, including non-powers of two, for the same mean step.
        scenarios = []
        for width in range(1, batch+1):
            redundant = sum(((n-1)//width)*freq for n, freq in multiplicities.items())
            scenarios.append((width, redundant*payload/(steps*1e9)))
        result["max_expert_rows"] = max(multiplicities)
    for target in (70, 90):
        budget = result[f"target{target}_ms"]
        result[f"peak{target}_slack_GB"] = budget*2.450-mixed
        result[f"stream{target}_slack_us"] = (budget-mixed/stream)*1000
        result[f"stream{target}_deficit_GB"] = max(0, mixed-budget*stream)
        # Zero means none of the measured group widths fits the reference.
        result[f"stream{target}_first_fitting_width"] = next(
            (w for w, extra in scenarios if mixed+extra <= budget*stream), 0)
    if step_ms is not None:
        if not math.isfinite(step_ms) or step_ms <= 0:
            raise ValueError("step_ms must be positive and finite")
        result.update(modeled_useful_pct=100*useful/(2.450*step_ms),
                      gap70_ms=step_ms-result["target70_ms"],
                      gap90_ms=step_ms-result["target90_ms"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["qwen4", "glm53"])
    p.add_argument("batch", type=int)
    p.add_argument("log")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--warmup", type=int)
    p.add_argument("--stream-gbps", type=float, default=2287,
                   help="Per-card mixed traffic scenario, default Astra stream reference")
    p.add_argument("--step-ms", type=float, help="Matched ordinary warm wall ms per step")
    p.add_argument("--verify-ids", action="store_true",
                   help="Require full rank-zero ROUTE_IDS and verify every measured step")
    a = p.parse_args()
    warmup = a.warmup if a.warmup is not None else (2 if a.model == "qwen4" else 3)
    open_log = gzip.open if a.log.endswith(".gz") else open
    with open_log(a.log, "rt", encoding="utf-8") as stream:
        print(" ".join(f"{k}={v:.4f}" for k,v in
                       summarize(stream, a.model, a.batch, a.steps, warmup,
                                 step_ms=a.step_ms, stream_gbps=a.stream_gbps, verify_ids=a.verify_ids).items()))
