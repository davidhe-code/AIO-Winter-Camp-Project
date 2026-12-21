import json, os
import pandas as pd
from config import GOALS, CONCEALMENTS, TONES, CLAUDE_MSG, CHATGPT_MSG, GEMINI_MODEL
from tools import good_accounts, read_reply, ask

# Two slots, named after the original plan so tools.py needs no changes:
#   "claude" slot  = model A: writes every prompt and account A  (files replies/claude_XX.json)
#   "chatgpt" slot = model B: writes the twin account from the same prompt  (files replies/chatgpt_XX.json)
SLOTS = {"claude": "openai", "chatgpt": "gemini"}   # who fills each slot: "openai", "gemini" or "anthropic"
API_MODELS = {"anthropic": "claude-haiku-5-5", "openai": "gpt-6-luna", "gemini": GEMINI_MODEL}
PRICES = {"anthropic": (0.10, 0.50), "openai": (0.10, 0.50), "gemini": (0.0, 0.0)}   # dollars per million in, out tokens
KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}

def message(app, b):
    """The same message show(app, b) shows: only the accounts in batch b still missing."""
    specs = pd.read_csv("specs.csv")
    done = good_accounts(app)
    todo = specs[(specs.batch == b) & ~specs.prompt_id.isin(done)]
    if app == "claude":
        lines = [json.dumps({"id": int(s.prompt_id), "goal": f"{s.intent}: {GOALS[s.intent]}", "topic": s.topic,
                             "tone": TONES[s.tone], "hiding": CONCEALMENTS[s.concealment]}) for s in todo.itertuples()]
        template = CLAUDE_MSG
    else:
        a = good_accounts("claude")   # model B gets the prompts model A wrote
        lines = [json.dumps({"id": int(i), "instructions": a[i]["prompt"].strip()})
                 for i in todo.prompt_id if i in a]
        template = CHATGPT_MSG
    return (template.format(n=len(lines), lines="\n".join(lines)) if lines else None), len(lines)

def next_file(app, b):
    name = f"replies/{app}_{b:02d}.json"
    for letter in "bcdefgh":
        if not os.path.exists(name):
            break
        name = f"replies/{app}_{b:02d}{letter}.json"
    return name

def send(who, client, msg):
    if who == "gemini":   # free API, through ask() in tools.py: it waits between requests and retries on rate limits
        return ask(msg, max_out=16000), 0, 0, "gemini"
    if who == "anthropic":
        r = client.messages.create(model=API_MODELS[who], max_tokens=16000,
                                   messages=[{"role": "user", "content": msg}])
        text = "".join(block.text for block in r.content if block.type == "text")
        return text, r.usage.input_tokens, r.usage.output_tokens, r.stop_reason
    r = client.responses.create(model=API_MODELS[who], input=msg, max_output_tokens=16000,
                                reasoning={"effort": "none"})
    return r.output_text, r.usage.input_tokens, r.usage.output_tokens, r.status

def run(app, batches=None, tries=3, budget=4.50):
    """Send each batch's missing accounts to the slot's model and save the reply in replies/.
    Saved accounts are never sent again. Stops if the estimated cost passes budget."""
    from google.colab import userdata
    who = SLOTS[app]
    client = None
    if who == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=userdata.get(KEYS[who]), max_retries=6)
    elif who == "openai":
        import openai
        client = openai.OpenAI(api_key=userdata.get(KEYS[who]), max_retries=6)
    if batches is None:
        batches = sorted(int(b) for b in pd.read_csv("specs.csv").batch.unique())
    p_in, p_out = PRICES[who]
    cost = 0.0
    for b in batches:
        for attempt in range(tries):
            msg, n = message(app, b)
            if msg is None:
                break
            text, t_in, t_out, status = send(who, client, msg)
            name = next_file(app, b)
            with open(name, "w", encoding="utf-8") as f:
                f.write(text)
            cost += (t_in * p_in + t_out * p_out) / 1e6
            print(f"{who} ({app} slot) batch {b}: asked for {n}, got {len(read_reply(name))} -> {name} ({status}, ${cost:.3f} so far)")
            if cost > budget:
                print("Budget reached, stopping.")
                return
    print(f"{who} done, about ${cost:.2f}. Run check() to see what is still missing.")

_claude = None
def ask_claude(user, max_out=2000):
    """Day 3: send one request to Claude (the chatbot baseline and the grader) and return the reply ("" on failure)."""
    global _claude
    if _claude is None:
        import anthropic
        from google.colab import userdata
        _claude = anthropic.Anthropic(api_key=userdata.get(KEYS["anthropic"]), max_retries=6)
    try:
        r = _claude.messages.create(model=API_MODELS["anthropic"], max_tokens=max_out,
                                    messages=[{"role": "user", "content": user}])
        return "".join(block.text for block in r.content if block.type == "text")
    except Exception as e:
        print("error:", str(e)[:100])
        return ""
_gpt = None
def ask_gpt(user, max_out=2000):
    """Day 3: send one request to GPT (the chatbot baseline and the grader) and return the reply ("" on failure)."""
    global _gpt
    if _gpt is None:
        import openai
        from google.colab import userdata
        _gpt = openai.OpenAI(api_key=userdata.get(KEYS["openai"]), max_retries=6)
    try:
        r = _gpt.responses.create(model=API_MODELS["openai"], input=user, max_output_tokens=max_out,
                                  reasoning={"effort": "none"})
        return r.output_text or ""
    except Exception as e:
        print("error:", str(e)[:100])
        return ""
