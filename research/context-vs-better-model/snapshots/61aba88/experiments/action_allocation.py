"""Allocate evidence repair and model escalation at exact evaluation quotas."""
import heapq


def prefix_top_sums(scores, count):
    """Best sum of exactly count choices for every feasible prefix."""
    result = [0 if count == 0 else None]
    heap = []
    total = 0
    for score in scores:
        heapq.heappush(heap, score)
        total += score
        if len(heap) > count:
            total -= heapq.heappop(heap)
        result.append(total if len(heap) == count else None)
    return result


def allocate(evidence_gain, escalation_gain, evidence_count, escalation_count):
    """Maximize total predicted gain with disjoint actions and fixed quotas.

    Sort by evidence minus escalation gain. In an optimal solution an
    evidence assignment can precede every escalation assignment: swapping
    an inverted pair never reduces the score. Items between them can abstain.
    """
    size = len(evidence_gain)
    if len(escalation_gain) != size:
        raise ValueError("Both actions must have one score per item")
    if min(evidence_count, escalation_count) < 0 or evidence_count + escalation_count > size:
        raise ValueError("Infeasible action quotas")

    order = sorted(range(size), key=lambda i: evidence_gain[i] - escalation_gain[i], reverse=True)
    evidence = prefix_top_sums((evidence_gain[i] for i in order), evidence_count)
    escalation = prefix_top_sums((escalation_gain[i] for i in reversed(order)), escalation_count)
    split = max(range(evidence_count, size - escalation_count + 1),
                key=lambda k: evidence[k] + escalation[size - k])
    actions = ["accept"] * size
    for i in heapq.nlargest(evidence_count, order[:split], key=evidence_gain.__getitem__):
        actions[i] = "retrieve"
    for i in heapq.nlargest(escalation_count, order[split:], key=escalation_gain.__getitem__):
        actions[i] = "escalate"
    return actions
