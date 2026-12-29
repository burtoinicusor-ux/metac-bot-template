"""PrimeBOT: free analysis of resolved questions from review.json (no LLM calls)."""
import json, math, sys
from collections import defaultdict

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "review.json"))
qs = [q for q in d.get("questions", []) if q.get("forecasted") and q.get("scores")]

def P(*a):
    print("PRIMEBOT_A", *a)

# 1) score per tournament and per type
by = defaultdict(list)
for q in qs:
    s = q["scores"].get("spot_peer_score")
    if s is None: continue
    by[(q.get("project_name", "?")[:28], q.get("question_type"))].append(s)
P("== spot peer by tournament/type ==")
for k, v in sorted(by.items()):
    P(f"{k[0]:<28} {k[1]:<16} n={len(v):>3} mean={sum(v)/len(v):>7.1f} sum={sum(v):>8.1f}")

# 2) binary calibration
bins = defaultdict(lambda: [0, 0])
pairs = []
for q in qs:
    if q.get("question_type") != "binary": continue
    f = (q.get("forecast") or {}).get("probability_yes")
    r = q.get("resolution")
    if f is None or r not in ("yes", "no"): continue
    y = 1 if r == "yes" else 0
    pairs.append((f, y, q))
    b = min(int(f * 10), 9)
    bins[b][0] += 1; bins[b][1] += y
P("== binary calibration (bucket: n, predicted, actual) ==")
for b in range(10):
    n, k = bins[b]
    if n: P(f"{b*10:>2}-{b*10+10:<3}% n={n:>3} actual={100*k/n:5.1f}%")
if pairs:
    base = sum(y for _, y, _ in pairs) / len(pairs)
    P(f"binary n={len(pairs)} mean_pred={100*sum(f for f,_,_ in pairs)/len(pairs):.1f}% actual_yes={100*base:.1f}%")

    def logit(p): p = min(max(p, 1e-4), 1 - 1e-4); return math.log(p / (1 - p))
    def sig(x): return 1 / (1 + math.exp(-x))
    def logscore(ps):
        return sum(math.log(p if y else 1 - p) for p, (_, y, _) in zip(ps, pairs)) / len(pairs)
    raw = [f for f, _, _ in pairs]
    P(f"log score raw={logscore(raw):.4f}  (higher is better)")
    for a in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5):
        for lo in (0.0, 0.03):
            ps = [min(max(sig(a * logit(p)), lo or 1e-4), 1 - (lo or 1e-4)) for p in raw]
            P(f"stretch a={a:<4} clamp={lo:<4} log={logscore(ps):.4f}")
    # shift toward yes/no
    for sh in (-0.5, -0.25, 0.25, 0.5):
        ps = [sig(logit(p) + sh) for p in raw]
        P(f"shift {sh:+.2f} logit log={logscore(ps):.4f}")
    worst = sorted(pairs, key=lambda t: t[2]["scores"].get("spot_peer_score", 0))[:12]
    P("== worst binary ==")
    for f, y, q in worst:
        P(f"{q['scores'].get('spot_peer_score',0):7.1f} p={f:.2f} res={q['resolution']:<3} {q['title'][:90]}")

# 3) ensemble spread from traces
spreads = []
for q in qs:
    for t in q.get("traces") or []:
        fs = t.get("forecasters") or []
        vals = []
        for x in fs:
            if isinstance(x, dict):
                v = x.get("probability_yes") or x.get("prediction") or x.get("value")
                if isinstance(v, (int, float)): vals.append(v)
        if len(vals) >= 2: spreads.append(max(vals) - min(vals))
if spreads:
    P(f"ensemble spread n={len(spreads)} mean={sum(spreads)/len(spreads):.3f}")
costs = [t.get("cost") for q in qs for t in (q.get("traces") or []) if isinstance(t.get("cost"), (int, float))]
if costs: P(f"cost per run n={len(costs)} mean=${sum(costs)/len(costs):.4f}")
if qs and qs[0].get("traces"):
    fs0 = qs[0]["traces"][0].get("forecasters")
    P("forecaster sample", json.dumps(fs0)[:600])

# 4) leaderboard position
lb = d.get("leaderboard")
P("leaderboard type", type(lb).__name__, json.dumps(lb)[:1500] if lb else "")
