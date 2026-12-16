"""Plan independent rollouts while preserving their original simulator slots."""

from collections import defaultdict, deque
import math


def _is_real_int(value):
    return type(value) is int


def _is_finite_nonneg(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0.0


def pinned_batches(requests, *, slots, max_targets):
    """Return batches of {slot: trial_id} from (trial_id, original_slot) pairs.

    Supply one compatible group of ready trials at a time. Schedule dependent
    retries only after their predecessors finish. Unassigned slots are left to
    the backend. A fixed slot alone does not guarantee equivalent physics.
    """
    if not _is_real_int(slots) or not _is_real_int(max_targets) or not 1 <= max_targets <= slots:
        raise ValueError("Expected 1 <= max_targets <= slots")
    queues = defaultdict(deque)
    seen = set()
    for trial, slot in requests:
        if not _is_real_int(slot) or not 0 <= slot < slots:
            raise ValueError(f"Invalid simulator slot {slot!r}")
        if trial in seen:
            raise ValueError(f"Duplicate trial {trial!r}")
        seen.add(trial)
        queues[slot].append(trial)

    batches = []
    while queues:
        # Serve the most contended slots first. Within each slot keep FIFO.
        active = sorted(queues, key=lambda s: (-len(queues[s]), s))[:max_targets]
        batches.append({s: queues[s].popleft() for s in sorted(active)})
        for slot in active:
            if not queues[slot]:
                del queues[slot]
    return batches


def compose_slot_assignment(targets, filler_order, *, slots):
    """Merge pinned {slot: trial_id} targets into a full slot-ordered batch.

    Unassigned slots inherit filler_order[slot]. Rejects invalid slots, wrong
    batch width, or duplicate trial IDs across active targets and kept fillers.
    """
    if not _is_real_int(slots) or slots < 1:
        raise ValueError(f"Invalid slots {slots!r}")
    fillers = list(filler_order)
    if len(fillers) != slots:
        raise ValueError(f"Expected {slots} filler entries, got {len(fillers)}")
    if len(set(fillers)) != slots:
        raise ValueError("Duplicate trial IDs in filler_order")
    if not isinstance(targets, dict):
        raise ValueError("targets must be a {slot: trial_id} mapping")

    assigned = list(fillers)
    for slot, trial in targets.items():
        if not _is_real_int(slot) or not 0 <= slot < slots:
            raise ValueError(f"Invalid simulator slot {slot!r}")
        assigned[slot] = trial
    if len(set(assigned)) != slots:
        raise ValueError("Duplicate trial IDs across targets and filler slots")
    return assigned


def verify_slot_order(actual, expected):
    """Raise ValueError unless runtime slot order matches the planned order."""
    got = list(actual)
    want = list(expected)
    if len(got) != len(want) or len(set(want)) != len(want):
        raise ValueError(f"Invalid slot count or duplicates: got={got!r} expected={want!r}")
    if got != want:
        raise ValueError(f"Runtime slot order mismatch: got={got!r} expected={want!r}")


def _validate_run(record, label):
    if not isinstance(record, dict):
        raise ValueError(f"{label} run must be a dict")
    gpu = record.get("gpu_uuid")
    if not isinstance(gpu, str) or not gpu.strip():
        raise ValueError(f"{label} run missing gpu_uuid")
    seconds = record.get("seconds")
    if not _is_finite_nonneg(seconds) or seconds <= 0.0:
        raise ValueError(f"{label} run requires positive finite seconds")
    for key in ("warm_seconds", "queue_seconds"):
        if key in record and record[key] is not None and not _is_finite_nonneg(record[key]):
            raise ValueError(f"{label} run invalid {key}")
    qual = list(record.get("qualified", ()))
    if len(set(qual)) != len(qual):
        raise ValueError(f"{label} run has duplicate qualified targets")
    off = list(record.get("official_qualified", qual))
    if len(set(off)) != len(off):
        raise ValueError(f"{label} run has duplicate official_qualified targets")
    return gpu.strip(), float(seconds), set(qual), set(off)


def summarize_paired_ab(pairs, *, expected_targets):
    """Summarize same-GPU paired A/B runs without inflating ratios on mismatch.

    Each item in `pairs` is a dict with keys `order` ("AB" or "BA"), `a`, and `b`.
    Speedup ratio (A_seconds / B_seconds) is reported ONLY when both arms qualify
    the exact same non-empty target set matching `expected_targets` on every pair.
    """
    expected = set(expected_targets)
    if not pairs:
        raise ValueError("Expected at least one paired A/B entry")

    pair_rows = []
    total_a = total_b = 0.0
    warm_a = warm_b = 0.0
    queue_a = queue_b = 0.0
    has_warm = True
    all_matched_expected = bool(expected)
    all_official_matched = True

    for idx, pair in enumerate(pairs):
        order = pair.get("order")
        if order not in ("AB", "BA"):
            raise ValueError(f"Pair {idx} invalid order {order!r}")
        a_gpu, a_sec, a_qual, a_off = _validate_run(pair.get("a"), f"pair[{idx}].a")
        b_gpu, b_sec, b_qual, b_off = _validate_run(pair.get("b"), f"pair[{idx}].b")
        if a_gpu != b_gpu:
            raise ValueError(f"Pair {idx} GPU UUID mismatch: A={a_gpu} vs B={b_gpu}")

        a_warm = pair["a"].get("warm_seconds")
        b_warm = pair["b"].get("warm_seconds")
        if a_warm is None or b_warm is None:
            has_warm = False
        else:
            warm_a += float(a_warm)
            warm_b += float(b_warm)
        queue_a += float(pair["a"].get("queue_seconds") or 0.0)
        queue_b += float(pair["b"].get("queue_seconds") or 0.0)

        same_expected = bool(expected) and a_qual == expected and b_qual == expected
        ratio = (a_sec / b_sec) if same_expected else None
        all_matched_expected = all_matched_expected and same_expected

        same_official = bool(a_off) and a_off == b_off
        off_ratio = (a_sec / b_sec) if same_official else None
        all_official_matched = all_official_matched and same_official

        total_a += a_sec
        total_b += b_sec
        pair_rows.append(dict(
            order=order,
            gpu_uuid=a_gpu,
            a_seconds=a_sec,
            b_seconds=b_sec,
            a_qualified=len(a_qual),
            b_qualified=len(b_qual),
            a_throughput=len(a_qual) / a_sec,
            b_throughput=len(b_qual) / b_sec,
            speedup_ratio=ratio,
            a_official=len(a_off),
            b_official=len(b_off),
            official_speedup_ratio=off_ratio,
        ))

    return dict(
        pairs=pair_rows,
        a_total_seconds=total_a,
        b_total_seconds=total_b,
        a_warm_seconds=warm_a if has_warm else None,
        b_warm_seconds=warm_b if has_warm else None,
        a_queue_seconds=queue_a,
        b_queue_seconds=queue_b,
        speedup_ratio=(total_a / total_b) if all_matched_expected else None,
        warm_speedup_ratio=(warm_a / warm_b) if (all_matched_expected and has_warm and warm_b > 0) else None,
        official_speedup_ratio=(total_a / total_b) if all_official_matched else None,
    )
