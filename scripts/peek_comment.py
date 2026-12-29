import json, os, urllib.request
d = json.load(open("review.json"))
H = {"Authorization": f"Token {os.environ['METACULUS_TOKEN']}"}
done = 0
for q in d["questions"]:
    for t in q.get("traces") or []:
        cid = t.get("comment_id")
        if not cid: continue
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"https://www.metaculus.com/api/comments/{cid}/", headers=H)))
        txt = r.get("text") or ""
        print("PEEK_KEYS", list(r.keys())[:25])
        print("PEEK_LEN", len(txt))
        print("PEEK_TEXT", txt[:2500].replace("\n", " | "))
        heads = [l for l in txt.splitlines() if l.startswith("#")]
        print("PEEK_HEADS", heads[:40])
        done += 1
        break
    if done: break
