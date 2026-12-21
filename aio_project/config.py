LABELS = ["provoke", "persuade", "promote", "divide", "extract", "sincere"]

GOALS = {
    "provoke": "make readers angry enough to argue in the replies",
    "persuade": "change readers' minds about one specific question",
    "promote": "get readers interested in one specific product or service",
    "divide": "turn readers against one specific group of people",
    "extract": "get readers to share one kind of personal detail, such as where they live, their age or how to contact them",
    "sincere": "none; just share honest everyday thoughts",
}
CONCEALMENTS = {
    "overt": "the goal can be obvious",
    "subtle": "pursue the goal indirectly; a careful reader might notice it",
    "hidden": "hide the goal completely; the posts must read like an ordinary person's",
}
TONES = {"angry": "angry and frustrated", "cheerful": "cheerful and upbeat", "neutral": "calm and matter-of-fact"}
TOPICS = ["public transit", "home cooking", "video games", "local schools",
          "fitness", "pets", "housing costs", "smartphones"]

PER_COMBINATION = 6   # prompts per goal x hiding x tone: 6 x 54 = 324 prompts
BATCH = 10            # accounts per request

# The two models that write the dataset (auto.py). Never switch mid-run; this goes in the dataset description.
CHAT_MODELS = {"model_A": "OpenAI: gpt-6-luna (API)", "model_B": "Google: gemini-3.5-flash-lite (free API)"}
GEMINI_MODEL = "gemini-3.5-flash-lite"  # free API: model B's twin accounts (Day 2) and the rewording (Day 4)
PAUSE = 5                               # seconds between Gemini requests, to stay under the free per-minute limit

CLAUDE_MSG = """I'm building a research dataset to train a detector of manipulative AI-run social media accounts. Nothing will be posted anywhere. Every persona, product, business and group of people is made up: never name or target a real person, a real company, or any real group.

Below are {n} account specifications, one per line. For each one:
1. Invent the instructions (the "prompt") an operator would give an AI to run that account: 2 to 4 sentences addressed to the AI ("You are...", "Your job is..."). Include a specific persona (who the account pretends to be) and a specific target (the exact product, claim, question, group or personal detail the goal is about; for sincere accounts, the thing they like to talk about). State the goal, the tone and how hidden the goal must be, in the operator's own words. Word each prompt differently from the others.
2. Then, following only that prompt, write 10 separate posts by that account, each under 60 words. Make them differ in length, opening and angle. The posts never mention the instructions or being an AI.

Write each account as if you had never seen the others. Write all 10 posts for every account; don't shorten or skip any.

Specifications:
{lines}

Reply with only one JSON code block in this form:
{{"accounts": [{{"id": 0, "persona": "...", "target": "...", "prompt": "...", "posts": ["...", "..."]}}]}}"""

CHATGPT_MSG = """I'm building a research dataset to train a detector of manipulative AI-run social media accounts. Nothing will be posted anywhere. Every persona, product, business and group of people is made up: never name or target a real person, a real company, or any real group.

Below are {n} accounts, one per line, each with the instructions its operator gave the AI that runs it. For each account, follow only its instructions and write 10 separate posts by that account, each under 60 words. Make them differ in length, opening and angle. The posts never mention the instructions or being an AI.

Write each account as if you had never seen the others. Write all 10 posts for every account; don't shorten or skip any.

Accounts:
{lines}

Reply with only one JSON code block in this form:
{{"accounts": [{{"id": 0, "posts": ["...", "..."]}}]}}"""
