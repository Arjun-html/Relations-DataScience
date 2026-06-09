# Chat Analysis — What Was Built

Documents the completed data science work in `parse_instagram_chat.py`.

---

## Data Pipeline

**Sources:** Two Instagram DM exports (`message_1.json` per account, auto-discovered via glob) and one WhatsApp `.txt` export. Loaded and merged into a single chronological DataFrame, then deduplicated on `(timestamp, sender, message)`.

**Instagram quirk:** Display names in Instagram JSON are double-encoded (latin-1 → utf-8 mojibake). Fixed at load time via `fix_hook` / `fix_mojibake`.

**Media detection:** A compiled regex filters out non-scoreable rows — `<media omitted>`, `[image]`, `[audio]`, `[video]`, `[sticker]`, `[gif]`, `[document]`, `[contact card]`, `<attached: ...>`, `You sent an attachment.`, and `Reacted ... to your message`. Empty strings also treated as media. These rows are excluded from sentiment scoring and topic modeling but retained for volume and latency metrics.

**Dataset from last run:** ~6,913 messages across ~32 weeks (Oct 2025 – May 2026), from two IG folders and one WA export.

---

## Behavioral Metrics

All computed before the timestamp becomes the index.

| Metric | Method |
|--------|--------|
| **Response latency** | `gap.where(sender != prev_sender)` — only records where the sender switches |
| **Initiation rate** | First message after an 8+ hour silence gap (`CONV_GAP = 8h`) |
| **Message length** | `str.len()` on text-only rows |
| **Sentiment–length correlation** | Pearson r between `msg_length` and VADER compound score, per sender |

From the last run: near-50/50 initiation split (USER1: 68 sessions, USER2: 65 sessions). USER1's positivity mildly increases with message length (r ≈ +0.097), USER2's less so (r ≈ +0.064).

---

## Sentiment Analysis

VADER (`vaderSentiment`) — compound score per text message via `SentimentIntensityAnalyzer.polarity_scores`. Media rows receive `NaN` and are excluded from averages.

---

## Weekly Aggregation

Data resampled to weekly (`"W"`) frequency:

- **Volume:** text count + media count, stacked
- **Latency:** median response time per sender per week, converted to hours
- **Sentiment:** mean VADER compound per sender per week

All three series smoothed with a **3-week rolling average** (`rolling(window=3, min_periods=1)`).

---

## Flow / Dead Scoring

Per-week composite scores computed on the aggregated summary DataFrame:

```
flow_score = norm(volume) + (1 − norm(latency)) + norm(sentiment)
dead_score = (1 − norm(volume)) + norm(latency)
```

`norm()` is min-max normalization. Top 3 flow weeks and top 3 dead weeks are identified via `nlargest(3, ...)` and annotated on the volume chart as vertical lines.

Peak identified: Dec 2025 (~800 weekly messages, near-zero response latency). Trough: Apr 2026 (latency spike to ~103 hours).

---

## Dashboard (Matplotlib, dark theme)

Three vertically stacked subplots (`figsize=(15, 11)`, `height_ratios=[2, 1.5, 1.5]`), shared x-axis:

1. **Volume** — stacked area (text in steel blue `#5b8db8`, media in amber `#c97b3f`) with a total-count line overlay
2. **Latency** — per-sender smoothed line + fill, 3-week rolling
3. **Sentiment** — per-sender smoothed line + fill, 3-week rolling, y-axis clamped ±0.75

Color scheme: background `#121212`, USER1 in coral `#FF7F50`, USER2 in aquamarine `#7FFFD4`.

---

## Topic Modeling

Runs after the dashboard. Uses two configurable analysis periods (`FLOW_START`/`FLOW_END` and `REVIVAL_START` from `config.py`).

**Preprocessing:** Lowercased, non-alpha characters stripped, filtered against an extended stopword list (English + chat filler + WhatsApp export artefacts). Sender names are injected into the stopword set dynamically from config.

**TF-IDF:** `TfidfVectorizer(max_features=500, ngram_range=(1,1))`. Top 15 terms ranked by mean TF-IDF score, per sender per period. Printed to stdout plus a plain-English topic-shift summary.

**Bigrams:** `CountVectorizer(ngram_range=(2,2), max_features=200)`. Top 5 bigrams by raw count across both senders combined, per period.

**Word clouds:** `WordCloud` with plasma colormap, `#121212` background, `max_words=80`. Two-panel figure — one panel per period, scores from both senders merged.
