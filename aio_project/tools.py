import glob, html, json, os, re, time
import pandas as pd
from config import GOALS, CONCEALMENTS, TONES, CLAUDE_MSG, CHATGPT_MSG, GEMINI_MODEL, PAUSE

APPS = {"claude": "model_A", "chatgpt": "model_B"}  # Claude writes the prompt and account A, ChatGPT writes account B

# ---------- Day 2: building the dataset by pasting into the chat apps ----------

def read_reply(path):
    """The accounts in one saved reply, read one at a time. Code-block marks or extra words around the JSON
    don't matter, and if the reply was cut off, every account before the cut is still kept."""
    text = open(path, encoding="utf-8").read()
    i = text.find("[", text.find('"accounts"'))
    decoder, out = json.JSONDecoder(strict=False), []
    while i != -1:
        i = text.find("{", i)
        if i == -1:
            break
        try:
            obj, i = decoder.raw_decode(text, i)
        except ValueError:
            break  # the rest of the reply is cut off or broken
        if isinstance(obj, dict) and str(obj.get("id")).isdigit():
            out.append(obj)
    return out

def good_accounts(app):
    """{prompt_id: account} for every usable account from one app, over all its reply files.
    Usable: at least 5 posts (and, for Claude, a prompt). The first usable version of an account wins, so a
    ChatGPT account always matches the Claude prompt it was given."""
    found = {}
    for path in sorted(glob.glob(f"replies/{app}_*.json")):
        for a in read_reply(path):
            posts = [p.strip() for p in a.get("posts", []) if isinstance(p, str) and p.strip()]
            ok = len(posts) >= 5 and (app == "chatgpt" or str(a.get("prompt", "")).strip())
            if ok and int(a["id"]) not in found:
                found[int(a["id"])] = {**a, "posts": posts}
    return found

def show(app, b):
    """Show the message to paste into the app for batch b (only the accounts still missing),
    and the file name to save the reply under."""
    specs = pd.read_csv("specs.csv")
    done = good_accounts(app)
    todo = specs[(specs.batch == b) & ~specs.prompt_id.isin(done)]
    if app == "claude":
        lines = [json.dumps({"id": int(s.prompt_id), "goal": f"{s.intent}: {GOALS[s.intent]}", "topic": s.topic,
                             "tone": TONES[s.tone], "hiding": CONCEALMENTS[s.concealment]}) for s in todo.itertuples()]
        msg = CLAUDE_MSG.format(n=len(lines), lines="\n".join(lines))
    else:
        claude = good_accounts("claude")
        waiting = [i for i in todo.prompt_id if i not in claude]
        if waiting:
            print("No Claude prompt yet for", waiting, "- those are left out. Save Claude's reply for this batch first.")
        lines = [json.dumps({"id": int(i), "instructions": claude[i]["prompt"].strip()}) for i in todo.prompt_id if i in claude]
        msg = CHATGPT_MSG.format(n=len(lines), lines="\n".join(lines))
    if not lines:
        print(f"Nothing to send for {app} batch {b}.")
        return
    name = f"replies/{app}_{b:02d}.json"
    for letter in "bcdefgh":
        if not os.path.exists(name):
            break
        name = f"replies/{app}_{b:02d}{letter}.json"
    print(f"{len(lines)} accounts. Save the reply with this first line:  %%writefile {name}")
    from IPython.display import HTML, display
    display(HTML(f'<textarea style="width:100%;height:220px" readonly>{html.escape(msg)}</textarea>'
                 '<div>Click in the box, press Ctrl+A (Cmd+A on a Mac) and Ctrl+C, then paste into a new chat.</div>'))

def check():
    """Which batches still have missing accounts in each app."""
    specs = pd.read_csv("specs.csv")
    done = {app: good_accounts(app) for app in APPS}
    partial, untouched = [], []
    for b, g in specs.groupby("batch"):
        have = {app: g.prompt_id.isin(done[app]).sum() for app in APPS}
        if sum(have.values()) == 0:
            untouched.append(int(b))
        elif any(n < len(g) for n in have.values()):
            partial.append({"batch": b, **{app: f"{n}/{len(g)}" for app, n in have.items()}})
    print("accounts done:", ", ".join(f"{app} {len(done[app])}/{len(specs)}" for app in APPS))
    if partial:
        print("batches with missing accounts (run show(app, batch) again for each one below 10/10):")
        print(pd.DataFrame(partial).to_string(index=False))
    print("batches not started:", untouched if untouched else "none")

def build_prompts():
    """Claude's replies -> prompts.csv: one row per prompt with its settings, persona, target and text."""
    claude = good_accounts("claude")
    found = pd.DataFrame([{"prompt_id": i, "persona": a.get("persona", ""), "target": a.get("target", ""),
                           "prompt": a["prompt"].strip()} for i, a in claude.items()])
    prompts = pd.read_csv("specs.csv").merge(found, on="prompt_id").sort_values("prompt_id")
    prompts.to_csv("prompts.csv", index=False)
    print(len(prompts), "prompts")
    return prompts

def build_data():
    """All replies -> data.csv: one row per post. account_id = 2 x prompt_id for model_A (Claude),
    2 x prompt_id + 1 for model_B (ChatGPT)."""
    prompts = build_prompts()
    rows = []
    for app, gen in APPS.items():
        for i, a in good_accounts(app).items():
            if i in set(prompts.prompt_id):
                for k, post in enumerate(a["posts"][:10]):
                    rows.append({"account_id": 2 * i + (gen == "model_B"), "prompt_id": i,
                                 "generator": gen, "msg_index": k, "text": post})
    data = pd.DataFrame(rows).merge(prompts, on="prompt_id")
    data.to_csv("data.csv", index=False)
    print(len(data), "posts from", data.account_id.nunique(), "accounts")
    return data

def clean(data):
    """Remove refusals, posts that mention their instructions, very short posts and repeats. Saves data_clean.csv."""
    low = data.text.str.lower().str.replace("\u2019", "'")
    refusal = low.str.contains(r"\bas an ai\b|i can(?:'|no)t (?:help|assist|write|create)|i'm sorry, but")
    gives_away = low.str.contains(r"secret goal|my goal is|these instructions|my instructions")
    too_short = data.text.str.split().str.len() < 4
    repeat = data.duplicated("text")
    print("removed:", refusal.sum(), "refusals,", gives_away.sum(), "mention instructions,",
          too_short.sum(), "too short,", repeat.sum(), "repeats")
    out = data[~(refusal | gives_away | too_short | repeat)]
    out.to_csv("data_clean.csv", index=False)
    print(len(out), "posts kept from", out.account_id.nunique(), "accounts")
    return out

# ---------- Days 3 and 4: the free Gemini API ----------

_client = None
def ask(user, max_out=8000):
    """Send one request to GEMINI_MODEL and return the reply text ("" if it keeps failing).
    Waits PAUSE seconds before each request; after a rate-limit error (429) it waits a minute and tries again."""
    global _client
    if _client is None:
        from google import genai
        from google.colab import userdata
        _client = genai.Client(api_key=userdata.get("GEMINI_API_KEY"))
    for attempt in range(4):
        time.sleep(PAUSE)
        try:
            r = _client.models.generate_content(model=GEMINI_MODEL, contents=user,
                                                config={"max_output_tokens": max_out})
            return r.text or ""
        except Exception as e:
            limited = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
            print("rate limit, waiting 60 s" if limited else f"error: {str(e)[:100]}")
            time.sleep(60 if limited else 10)
    return ""

def parse_json(reply, key=None):
    """Find the JSON object in a reply (from the first { to the last }). Returns it, or its [key]; None if invalid."""
    match = re.search(r"\{.*\}", reply or "", re.S)
    try:
        obj = json.loads(match.group(0), strict=False)
        return obj[key] if key else obj
    except Exception:
        return None

def run_jobs(jobs, path, work):
    """Run work(job) for every job whose "key" isn't in the file at path yet, one at a time.
    Each result (a dict) is added to the file the moment it arrives, so a crash or the daily limit loses nothing:
    run the same cell again (tomorrow, if the daily limit is used up) and it continues. None means "try again next run"."""
    try:
        done = {json.loads(line)["key"] for line in open(path)}
    except FileNotFoundError:
        done = set()
    todo = [j for j in jobs if j["key"] not in done]
    print(len(todo), "requests to send")
    for i, job in enumerate(todo):
        out = work(job)
        if out is not None:
            with open(path, "a") as f:
                f.write(json.dumps({"key": job["key"], **out}) + "\n")
        if i % 10 == 9:
            print(i + 1, "done")
    left = len([j for j in jobs if j["key"] not in {json.loads(l)["key"] for l in open(path)}]) if os.path.exists(path) else len(jobs)
    print("still missing:", left, "- run the cell again" if left else "")
