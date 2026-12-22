# Ulterior: what was this bot told to do?

AIO Winter Camp project by Albert and David, December 2026.

AI-run accounts post from a hidden system prompt. We fine-tuned Flan-T5-base to read an account's posts and write that hidden prompt back out. On 98 held-out test accounts it scores 0.764 similarity to the true prompt, against 0.655 for retrieval and 0.247 for a random guess.

- Website: https://davidhe-code.github.io/AIO-Winter-Camp-Project/ (`index.html`)
- Everything else is in `aio_project/`. The notebooks were written for Google Colab and read and write files in the Drive folder `MyDrive/aio_project`.

## Files in `aio_project/`

| File | What it is |
| --- | --- |
| `config.py`, `specs.csv`, `prompts.csv` | The prompt grid: 6 goals x 3 hiding levels x 3 tones, 324 prompts |
| `tools.py`, `auto.py` | Helpers that call the Claude, ChatGPT and Gemini APIs |
| `data.ipynb`, `chatgpt.ipynb` | Build the dataset: generate posts, clean them, split by prompt |
| `data.csv`, `data_clean.csv` | All 6,477 posts from 648 accounts (`data_clean.csv` is the one the models use) |
| `common.py` | Shared helpers: load accounts, join posts, embed, score |
| `models.ipynb` | Baselines, training the inverter, testing, bootstrap, examples |
| `DEMo.ipynb` | Type a post, get the guessed hidden prompt |
| `pred_*.csv` | Each method's guesses on the test accounts |
| `results.csv`, `task2.png` | Similarity scores by method and number of posts, and the chart |
| `grades_*.csv`, `results_fields*.csv`, `raw_*.jsonl` | Part-by-part grading of the guesses |
| `examples.csv` | Example guesses next to the true prompts |

## Not included

- The trained model (`inverter/`, about 1 GB). It is in Google Drive in `aio_project/inverter`.
- The raw API replies in `replies/`; their contents are already in `data.csv`.

## API keys

The code reads keys only from Colab Secrets (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN`). Never put a key in a file in this folder.
