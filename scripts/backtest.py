"""PrimeBOT backtest: replay resolved binary questions with the research the bot had at the time.

No leakage from search: the research text is taken from the bot's own published comment
(written before the question closed). Only the forecasting model changes.
Free OpenRouter models (ids ending in :free) cost nothing.

Env:
  METACULUS_TOKEN, OPENROUTER_API_KEY
  BT_MODELS   comma-separated OpenRouter model ids
  BT_MAX      max questions (default 60)
"""
import asyncio, json, math, os, re, statistics, sys, time, urllib.request

import httpx

REVIEW = sys.argv[1] if len(sys.argv) > 1 else "review.json"
MODELS = [m.strip() for m in os.getenv("BT_MODELS", "").split(",") if m.strip()]
MAX_Q = int(os.getenv("BT_MAX", "60"))
MT = {"Authorization": f"Token {os.environ['METACULUS_TOKEN']}"}
OR_KEY = os.environ["OPENROUTER_API_KEY"]

STEPS = """Before answering, you MUST write these six steps in this exact order, each under its own label, each ending with the written result asked for:
STEP 1 - PAST: How often did this happen in similar past cases (the reference class)? First use the record of the SAME people or organizations in the last 1-2 years, and only then the general class. Name the reference class. RESULT: a base rate as a percentage.
STEP 2 - PRESENT: What do the news from the last few days say, which SCHEDULED EVENTS before the deadline could make it happen, and what is the outcome if nothing changes (the status quo)? RESULT: one sentence stating the status quo outcome.
STEP 3 - CASE FOR YES: The single strongest argument that the outcome will be Yes.
STEP 4 - CASE FOR NO: The single strongest argument that the outcome will be No.
STEP 5 - TIME LEFT: How much time is left until the deadline, what would have to happen before then, and how likely that is.
STEP 6 - FINAL NUMBER: Start from the base rate in Step 1 and adjust it using Steps 2 to 5, each adjustment with its sign and size. RESULT: the final percentage.

Avoid extreme probabilities (below 3% or above 97%) unless the evidence is overwhelming.
"Not announced yet" is weak evidence: visits, delegations, phone calls and similar things are usually announced only days before they happen.

The last thing you write is your final answer as: "Probability: ZZ%", 0-100"""


def mget(url, tries=6):
    for i in range(tries):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=MT), timeout=60))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(10 * (i + 1)); continue
            raise
    raise RuntimeError("metaculus rate limited")


def research_from_comment(text):
    m = re.search(r"^# RESEARCH\s*$(.*?)^# FORECASTS", text, re.S | re.M)
    return (m.group(1) if m else "").strip()


def build_items():
    d = json.load(open(REVIEW))
    items = []
    for q in d["questions"]:
        if q.get("question_type") != "binary" or q.get("resolution") not in ("yes", "no"):
            continue
        f = (q.get("forecast") or {}).get("probability_yes")
        tr = [t for t in (q.get("traces") or []) if t.get("comment_id")]
        if f is None or not tr:
            continue
        items.append(q)
    items = items[:MAX_Q]
    out = []
    for q in items:
        t = q["traces"][0]
        try:
            c = mget(f"https://www.metaculus.com/api/comments/{t['comment_id']}/")
            time.sleep(1.4)
            post = mget(f"https://www.metaculus.com/api/posts/{q['post_id']}/")
            time.sleep(1.4)
        except Exception as e:
            print("BT_SKIP", q["post_id"], e); continue
        res = research_from_comment(c.get("text") or "")
        qq = post.get("question") or {}
        if not res:
            print("BT_SKIP_NORESEARCH", q["post_id"]); continue
        day = (q.get("forecast_time") or t.get("run_time") or "")[:10]
        prompt = (
            "You are a professional forecaster interviewing for a job.\n\nYour interview question is:\n"
            f"{qq.get('title') or q['title']}\n\nQuestion background:\n{qq.get('description','')}\n\n"
            "This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:\n"
            f"{qq.get('resolution_criteria','')}\n\n{qq.get('fine_print','')}\n\n"
            f"Your research assistant says:\n{res}\n\nToday is {day}.\n\n{STEPS}"
        )
        out.append({"post_id": q["post_id"], "title": q["title"], "y": 1 if q["resolution"] == "yes" else 0,
                    "orig": float(q["forecast"]["probability_yes"]), "prompt": prompt,
                    "spot_peer": q["scores"].get("spot_peer_score")})
    return out


async def ask(client, sem, model, prompt):
    async with sem:
        for i in range(6):
            try:
                r = await client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={"Authorization": f"Bearer {OR_KEY}"},
                    json={"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 6000},
                    timeout=300,
                )
                if r.status_code in (429, 502, 503):
                    await asyncio.sleep(20 * (i + 1)); continue
                j = r.json()
                txt = j["choices"][0]["message"].get("content") or ""
                m = re.findall(r"Probability:\s*([0-9]+(?:\.[0-9]+)?)\s*%", txt)
                if not m:
                    return None, "noparse"
                p = float(m[-1]) / 100
                return min(max(p, 0.01), 0.99), None
            except Exception as e:
                err = str(e)[:120]
                await asyncio.sleep(10 * (i + 1))
        return None, "failed"


def ls(p, y):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p if y else 1 - p)


def shrink(p, a=0.8):
    p = min(max(p, 1e-4), 1 - 1e-4)
    x = math.log(p / (1 - p)) * a
    return 1 / (1 + math.exp(-x))


async def main():
    items = build_items()
    print("BT_ITEMS", len(items))
    sem = asyncio.Semaphore(3)
    async with httpx.AsyncClient() as client:
        for model in MODELS:
            tasks = [ask(client, sem, model, it["prompt"]) for it in items]
            res = await asyncio.gather(*tasks)
            ok = 0
            for it, (p, err) in zip(items, res):
                it.setdefault("m", {})[model] = p
                ok += p is not None
            print("BT_MODEL_DONE", model, f"ok={ok}/{len(items)}")
    # scoring on questions where every model answered
    usable = [it for it in items if all(it["m"].get(m) is not None for m in MODELS)]
    print("BT_USABLE", len(usable))
    if not usable:
        return
    def report(name, getp):
        v = [ls(getp(it), it["y"]) for it in usable]
        rel = [ls(getp(it), it["y"]) - ls(it["orig"], it["y"]) for it in usable]
        print(f"BT_SCORE {name:<55} log={sum(v)/len(v):.4f}  vs_original={100*sum(rel)/len(rel):+.1f} pts/q")
    report("original (gpt-5-mini, live)", lambda it: it["orig"])
    report("original shrunk a=0.8", lambda it: shrink(it["orig"]))
    for m in MODELS:
        report(m, lambda it, m=m: it["m"][m])
        report(m + " shrunk", lambda it, m=m: shrink(it["m"][m]))
    if len(MODELS) > 1:
        report("ensemble median", lambda it: statistics.median(it["m"].values()))
        report("ensemble mean", lambda it: statistics.mean(it["m"].values()))
        report("ensemble mean shrunk", lambda it: shrink(statistics.mean(it["m"].values())))
        report("ensemble mean + original", lambda it: statistics.mean(list(it["m"].values()) + [it["orig"]]))
    json.dump([{k: v for k, v in it.items() if k != "prompt"} for it in items], open("backtest_results.json", "w"), indent=1)


asyncio.run(main())
