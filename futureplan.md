# Future Plan — Personality Fine-Tuning (Digital Twin)

Documents the next phase: training a small LLM to replicate USER1's texting style.

---

## Objective

Fine-tune a small open-source model (Llama 3 or Mistral) via LoRA so it can generate replies in USER1's voice given a short conversation context. Intended as a **human-in-the-loop co-pilot** — USER1 reviews and selects AI-suggested replies rather than deploying a live autonomous bot.

---

## Training Data Generation (`generate_finetune.py`)

The dataset-generation script is written and complete. It has not yet been reviewed post-run.

**What it produces:** `USER1_personality_train.jsonl` — one JSONL line per training example in OpenAI chat format:

```json
{
  "messages": [
    {"role": "system",    "content": "<persona prompt from config.py>"},
    {"role": "user",      "content": "<5-message context window>"},
    {"role": "assistant", "content": "<USER1's actual reply>"}
  ]
}
```

**Filtering logic:**
- Only USER1's replies are used as training targets
- Media rows skipped (no scoreable content)
- Replies with ≤ 1 word skipped (avoids "ok" / "lol" spam)
- Phone numbers and email addresses scrubbed from both context and reply (`[PHONE]`, `[EMAIL]`)

**Expected output:** ~2,500 training pairs.

---

## Pending Steps

1. **Run `generate_finetune.py`** and inspect `USER1_personality_train.jsonl` — spot-check ~50 examples for correct context windows and reply quality.
2. **Tune the system prompt** in `config.py` — adjust persona description based on what the training pairs reveal about USER1's actual style.
3. **Filter review** — decide whether to raise the one-word filter threshold (e.g., skip replies ≤ 2 words) to reduce low-signal examples.
4. **Choose a fine-tuning platform** — options: OpenAI fine-tuning API (easiest, no local GPU needed), Hugging Face PEFT + LoRA (full control), Unsloth (fast LoRA for Llama/Mistral on consumer GPU).
5. **Train and evaluate** — run a few chat completions against held-out context windows and assess whether the model captures USER1's cadence (brevity, lowercase, specific shorthand).
6. **Build co-pilot interface** — a minimal UI or CLI that shows the last N messages and offers 2–3 generated reply options for USER1 to choose from or edit.
