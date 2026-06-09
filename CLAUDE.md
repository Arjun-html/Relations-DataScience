# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the scripts

```bash
# Full analysis pipeline: sentiment, behavioral stats, dashboard, topic modeling
python parse_instagram_chat.py

# Generate fine-tuning dataset
python generate_finetune.py
```

Dependencies: `pandas`, `matplotlib`, `vaderSentiment`, `scikit-learn`, `wordcloud`, `jsonlines`

## Architecture

Two standalone scripts share no imports from each other — they both reimplement the same loaders inline.

**`parse_instagram_chat.py`** — end-to-end analytics:
1. Loads Instagram JSONs (auto-discovered via `*/message_1.json` glob) and a single WhatsApp `.txt` export, merges and deduplicates them into one chronological DataFrame.
2. Adds VADER sentiment scores, response-time gaps, and media flags.
3. Computes weekly resampled series (volume, latency, sentiment) and derives `flow_score` / `dead_score` per week.
4. Prints a "Relationship Pulse Report" to stdout.
5. Renders a 3-subplot dark Matplotlib dashboard (volume → latency → sentiment).
6. Runs TF-IDF + bigram topic modeling for two configurable periods (set via `config.py`) and renders word clouds.

**`generate_finetune.py`** — fine-tuning data builder:
- Uses the same loaders and `name_map` as the analysis script (duplicated).
- Iterates over USER1's replies with a 5-message sliding context window.
- Filters out media rows and single-word replies, scrubs PII (phone/email), and writes `USER1_personality_train.jsonl` in OpenAI chat format (system + user + assistant).
- System prompt encodes USER1's texting voice for LoRA fine-tuning of Llama 3 / Mistral.

## Data layout

```
*/message_1.json                      # Instagram DM exports (one folder per conversation)
WhatsApp Chat with .../              # WhatsApp export folder
USER1_personality_train.jsonl        # Generated output — not committed
```

Instagram JSON strings are double-encoded (latin-1 → utf-8 mojibake); both scripts fix this via the `fix_hook` / `fix_mojibake` helpers at load time.

The `name_map` dict is the canonical identity resolver — built dynamically from `config.py` (`USER2_ALIASES`) so real names never appear in committed code.

## Fine-tuning intent

The `USER1_personality_train.jsonl` output targets LoRA fine-tuning to produce a "digital twin" of USER1's texting style. The system prompt in `config.py` defines the persona; adjust it there before regenerating. Target: ~2,500 training pairs. Review pairs for quality before uploading to a fine-tuning dashboard.
