# 0/1 Knapsack Blitz solver.
#
# Reads the batch from the only file in /input, writes one answer
# per case to /output/<id>.out. Every case meets one of the four
# bounds in the rules, so the solver picks per case:
#   - everything fits        -> sum of usable values
#   - n <= 30, huge W        -> meet in the middle
#   - n * W small            -> DP over capacities
#   - n * total value small  -> DP over values
# Both DPs pack all lanes into one big integer (SWAR): each lane
# holds one DP cell with a guard bit on top, so one big-int shift,
# add and lane-wise max/min updates every cell at C speed instead
# of a Python loop over cells. Tiny capacities use a plain list DP
# whose inner step is a single list comprehension.

import os
from bisect import bisect_right
from struct import unpack

_cache = {}


def _lanes(count, width):
    """(ones, guard bits, full mask) for count lanes of width bits."""
    key = (count, width)
    hit = _cache.get(key)
    if hit is None:
        ones = ((1 << (count * width)) - 1) // ((1 << width) - 1)
        hit = (ones, ones << (width - 1), (1 << (count * width)) - 1)
        _cache[key] = hit
    return hit


def _dp_capacity(items, cap, total_value):
    # Lane width: enough bits for any total value plus a guard bit,
    # rounded up to a byte so shifts stay cheap.
    width = (total_value.bit_length() + 8) & ~7
    if width < 16:
        width = 16
    ones, guard, full = _lanes(cap + 1, width)
    dp = 0
    for w, v in items:
        cand = ((dp + v * ones) << (w * width)) & full
        # lane-wise max(dp, cand): guard bit set where dp >= cand
        t = ((dp | guard) - cand) & guard
        mask = (t << 1) - (t >> (width - 1))
        dp = (dp & mask) | (cand & ~mask)
    return (dp >> (cap * width)) & ((1 << width) - 1)


def _dp_value(items, cap, total_value, total_weight):
    # dp[v] = lightest weight reaching value v; INF lanes stay INF
    # because a candidate built from INF loses the lane-wise min.
    if total_weight < (1 << 30):
        width, inf, fmt = 32, 1 << 30, "<%dI"
    else:
        width, inf, fmt = 64, 1 << 62, "<%dQ"
    ones, guard, full = _lanes(total_value + 1, width)
    dp = inf * ones
    dp &= ~((1 << width) - 1)  # value 0 costs weight 0
    low_inf = {}
    for w, v in items:
        fill = low_inf.get(v)
        if fill is None:
            # lanes below v must stay INF, not drop to 0 after shift
            fill = inf * (ones & ((1 << (v * width)) - 1))
            low_inf[v] = fill
        cand = (((dp + w * ones) << (v * width)) & full) | fill
        # lane-wise min(dp, cand): guard bit set where cand >= dp
        t = ((cand | guard) - dp) & guard
        mask = (t << 1) - (t >> (width - 1))
        dp = (dp & mask) | (cand & ~mask)
    cells = unpack(fmt % (total_value + 1),
                   dp.to_bytes((total_value + 1) * (width // 8), "little"))
    best = 0
    for v, w in enumerate(cells):
        if w <= cap:
            best = v
    return best


def _expand(items):
    """All subset weights and values by iterative doubling."""
    weights = [0]
    values = [0]
    for w, v in items:
        weights += [x + w for x in weights]
        values += [x + v for x in values]
    return weights, values


def _meet_in_middle(items, cap):
    half = len(items) // 2
    rws, rvs = _expand(items[half:])
    right = sorted((w, v) for w, v in zip(rws, rvs) if w <= cap)
    weights = []
    values = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            weights.append(w)
            values.append(v)
    answer = best
    lws, lvs = _expand(items[:half])
    for w, v in zip(lws, lvs):
        if w <= cap:
            total = v + values[bisect_right(weights, cap - w) - 1]
            if total > answer:
                answer = total
    return answer


def _branch_and_bound(items, cap, budget=6000):
    """Ratio-sorted DFS with a fractional-knapsack bound. Returns
    None when the node budget runs out (caller falls back)."""
    items = sorted(items, key=lambda x: -x[1] / x[0])
    n = len(items)
    cum_w = [0]
    cum_v = [0]
    for w, v in items:
        cum_w.append(cum_w[-1] + w)
        cum_v.append(cum_v[-1] + v)
    best = 0
    room = cap
    for w, v in items:
        if w <= room:
            room -= w
            best += v
    nodes = 0
    stack = [(0, cap, 0)]
    while stack:
        i, room, val = stack.pop()
        nodes += 1
        if nodes > budget:
            return None
        if val > best:
            best = val
        if i >= n:
            continue
        j = bisect_right(cum_w, cum_w[i] + room, i, n + 1) - 1
        bound = val + cum_v[j] - cum_v[i]
        if j < n:
            bound += (room - (cum_w[j] - cum_w[i])) * items[j][1] \
                // items[j][0] + 1
        if bound <= best:
            continue
        w, v = items[i]
        stack.append((i + 1, room, val))
        if w <= room:
            stack.append((i + 1, room - w, val + v))
    return best


def _pareto(items, cap, limit=300):
    """Nondominated (weight, value) frontier; None if it grows
    past the limit, where SWAR DP is cheaper."""
    front = [(0, 0)]
    for w, v in items:
        cand = [(fw + w, fv + v) for fw, fv in front if fw + w <= cap]
        merged = sorted(front + cand)
        front = []
        best = -1
        for fw, fv in merged:
            if fv > best:
                best = fv
                front.append((fw, fv))
        if len(front) > limit:
            return None
    return front[-1][1]


def _prune_same_weight(items, cap):
    """At most cap//w items of weight w can ever be taken; keep the
    most valuable ones. Collapses huge-n tiny-capacity cases."""
    buckets = {}
    for w, v in items:
        bucket = buckets.get(w)
        if bucket is None:
            buckets[w] = [v]
        else:
            bucket.append(v)
    kept = []
    for w, vs in buckets.items():
        room = cap // w
        if len(vs) > room:
            vs.sort(reverse=True)
            del vs[room:]
        kept.extend((w, v) for v in vs)
    return kept


def _prune_same_value(items, cap):
    """For one value, only the lightest items can be taken: keep
    the prefix whose total weight still fits the capacity."""
    buckets = {}
    for w, v in items:
        bucket = buckets.get(v)
        if bucket is None:
            buckets[v] = [w]
        else:
            bucket.append(w)
    kept = []
    for v, ws in buckets.items():
        ws.sort()
        room = cap
        for w in ws:
            if w > room:
                break
            room -= w
            kept.append((w, v))
    return kept


def _list_dp(items, cap):
    dp = [0] * (cap + 1)
    for w, v in items:
        dp[w:] = [a if a >= b + v else b + v
                  for a, b in zip(dp[w:], dp)]
    return dp[cap]


def solve_case(nums, start, count, cap):
    """Answer one case; items are nums[start:start+2*count] pairs."""
    end = start + 2 * count
    if count == 0 or cap == 0:
        return 0
    # Everything fits? Slice sums run in C and skip storing items.
    if sum(nums[start:end:2]) <= cap:
        return sum(nums[start + 1:end:2])
    items = []
    total_value = 0
    i = start
    while i < end:
        w = nums[i]
        v = nums[i + 1]
        if w <= cap and v:
            items.append((w, v))
            total_value += v
        i += 2
    n = len(items)
    if n == 0:
        return 0
    if n <= 30 and cap > 4096:
        answer = _branch_and_bound(items, cap)
        if answer is None:
            answer = _meet_in_middle(items, cap)
        return answer
    cap_cost = n * (cap + 1)
    val_cost = n * (total_value + 1)
    if cap_cost <= val_cost:
        if n > 4 * (cap + 1):
            items = _prune_same_weight(items, cap)
            n = len(items)
        if cap <= 160:
            return _list_dp(items, cap)
        if cap >= 2000 and n <= 400:
            answer = _pareto(items, cap)
            if answer is not None:
                return answer
        return _dp_capacity(items, cap, total_value)
    if n > 64:
        items = _prune_same_value(items, cap)
        total_value = sum(v for w, v in items)
    return _dp_value(items, cap, total_value,
                     sum(w for w, v in items))


def main():
    names = os.listdir("/input")
    name = names[0]
    with open("/input/" + name, "rb") as fh:
        nums = list(map(int, fh.read().split()))
    answers = []
    pos = 1
    for _ in range(nums[0]):
        count = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        answers.append(str(solve_case(nums, pos, count, cap)))
        pos += 2 * count
    out = "/output/" + name[:-3] + ".out" if name.endswith(".in") \
        else "/output/" + name + ".out"
    with open(out, "w") as fh:
        fh.write("\n".join(answers) + "\n")


main()
