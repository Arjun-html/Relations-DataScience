import json
import re
import sys
import base64
from io import BytesIO, StringIO
from datetime import datetime
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from config import USER1, USER2, USER2_ALIASES, WHATSAPP_PATH, FLOW_START, FLOW_END, REVIVAL_START

# ---------------------------------------------------------------------------
# Tee stdout → terminal + buffer so we can embed it in the HTML report
# ---------------------------------------------------------------------------

class _Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data)
    def flush(self):
        for s in self.streams:
            s.flush()

_text_buf = StringIO()
sys.stdout = _Tee(sys.__stdout__, _text_buf)

_fig_bufs: list[BytesIO] = []

# ---------------------------------------------------------------------------
# Canonical name map — built from config so no real names live in this file
# ---------------------------------------------------------------------------

name_map = {USER1: USER1}
for alias in USER2_ALIASES:
    name_map[alias] = USER2

# ---------------------------------------------------------------------------
# Mojibake fix (Instagram JSON quirk)
# ---------------------------------------------------------------------------

def fix_mojibake(text: str) -> str:
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text

def fix_hook(obj: dict) -> dict:
    return {k: fix_mojibake(v) if isinstance(v, str) else v for k, v in obj.items()}

# ---------------------------------------------------------------------------
# Instagram loader
# ---------------------------------------------------------------------------

def load_instagram(json_path: str) -> pd.DataFrame:
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f, object_hook=fix_hook)
    records = [
        {
            "timestamp": pd.to_datetime(msg["timestamp_ms"], unit="ms"),
            "sender":    name_map.get(msg.get("sender_name", ""), msg.get("sender_name", "")),
            "message":   msg.get("content", ""),
            "source":    "instagram",
        }
        for msg in data["messages"]
    ]
    return pd.DataFrame(records)

# ---------------------------------------------------------------------------
# WhatsApp loader
# ---------------------------------------------------------------------------

_WA_HEADER     = re.compile(r"^(\d{2}/\d{2}/\d{2}), (\d{1,2}:\d{2}\s[ap]m) - (.*?): (.*)$", re.IGNORECASE)
_WA_DATE_START = re.compile(r"^\d{2}/\d{2}/\d{2},")

def parse_whatsapp(file_path: str) -> pd.DataFrame:
    with open(file_path, encoding="utf-8") as f:
        raw_lines = f.readlines()
    merged: list[str] = []
    for line in raw_lines:
        line = line.rstrip("\n")
        if _WA_DATE_START.match(line):
            merged.append(line)
        elif merged:
            merged[-1] += " " + line.strip()
    records = []
    for line in merged:
        m = _WA_HEADER.match(line)
        if not m:
            continue
        date_str, time_str, sender, message = m.groups()
        records.append({
            "timestamp": pd.to_datetime(f"{date_str} {time_str}", format="%d/%m/%y %I:%M %p"),
            "sender":    name_map.get(sender, sender),
            "message":   message,
            "source":    "whatsapp",
        })
    return pd.DataFrame(records)

# ---------------------------------------------------------------------------
# Load & merge
# ---------------------------------------------------------------------------

# Auto-discover every message_1.json in any immediate subfolder.
ROOT = Path(__file__).parent
ig_paths = sorted(ROOT.glob("*/message_1.json"))

ig_frames: list[pd.DataFrame] = []
for path in ig_paths:
    frame = load_instagram(str(path))
    frame["folder"] = path.parent.name
    ig_frames.append(frame)
    print(f"Instagram  [{path.parent.name}]  {len(frame):>5} messages")

df_ig  = pd.concat(ig_frames, ignore_index=True) if ig_frames else pd.DataFrame()

df_wa  = parse_whatsapp(WHATSAPP_PATH)
print(f"WhatsApp                     {len(df_wa):>5} messages")
print()

df_raw = pd.concat([df_ig, df_wa], ignore_index=True).sort_values("timestamp")

# Drop exact duplicates (same timestamp + sender + message text).
# Overlapping exports or re-shares can produce identical rows.
before_dedup = len(df_raw)
df = (
    df_raw
    .drop_duplicates(subset=["timestamp", "sender", "message"])
    .reset_index(drop=True)
)
dupes_removed = before_dedup - len(df)
print(f"Rows before dedup  : {before_dedup:,}")
print(f"Duplicates removed : {dupes_removed:,}")
print(f"Final total        : {len(df):,}")
print()

# ---------------------------------------------------------------------------
# Media detection
# ---------------------------------------------------------------------------

_MEDIA_TAGS = re.compile(
    r"^\s*("
    r"<media omitted>"
    r"|\[image\]|\[audio\]|\[video\]|\[sticker\]|\[gif\]|\[document\]|\[contact card\]"
    r"|<attached:\s*.+>"
    r"|You sent an attachment\."       # Instagram reel/link share placeholder
    r"|Reacted .+ to your message"     # Instagram emoji reaction — not scoreable text
    r")\s*$",
    re.IGNORECASE,
)

def _is_media(text) -> bool:
    if not isinstance(text, str) or text.strip() == "":
        return True
    return bool(_MEDIA_TAGS.match(text))

df["is_media"] = df["message"].apply(_is_media)

# ---------------------------------------------------------------------------
# Sentiment — VADER compound score (text-only rows)
# ---------------------------------------------------------------------------

analyzer = SentimentIntensityAnalyzer()
df["sentiment_score"] = df.apply(
    lambda row: analyzer.polarity_scores(row["message"])["compound"]
    if not row["is_media"] else float("nan"),
    axis=1,
)

# ---------------------------------------------------------------------------
# Behavioral analysis  (all computed before timestamp becomes the index)
# ---------------------------------------------------------------------------

# Time gap from the previous message and whether the sender changed
df["prev_sender"]   = df["sender"].shift(1)
df["gap"]           = df["timestamp"].diff()

# Response time is only meaningful when the sender switches — represents how
# long it took this person to reply after the other person last spoke.
df["response_time"] = df["gap"].where(df["sender"] != df["prev_sender"])

# Message length (characters) for text messages only
df["msg_length"] = df["message"].str.len().where(~df["is_media"], other=0)

# --- Initiation rate ---
# A new conversation starts after 8+ hours of silence.
CONV_GAP    = pd.Timedelta("8h")
inits       = (
    df[df["gap"] >= CONV_GAP]
    .groupby("sender").size()
    .reindex([USER1, USER2], fill_value=0)
)
total_inits = inits.sum()

# --- Overall median response latency ---
overall_latency = (
    df[df["response_time"].notna()]
    .groupby("sender")["response_time"]
    .median()
)

# --- Sentiment vs message length (Pearson r, text messages only) ---
corr_results: dict[str, float] = {}
for sender, grp in df[~df["is_media"]].groupby("sender"):
    if len(grp) > 5:
        corr_results[sender] = grp["msg_length"].corr(grp["sentiment_score"])

# ---------------------------------------------------------------------------
# Weekly resampling
# ---------------------------------------------------------------------------

df = df.set_index("timestamp")

weekly_text  = df[~df["is_media"]]["message"].resample("W").count()
weekly_media = df[ df["is_media"]]["message"].resample("W").count()

all_weeks    = weekly_text.index.union(weekly_media.index)
weekly_text  = weekly_text.reindex(all_weeks, fill_value=0)
weekly_media = weekly_media.reindex(all_weeks, fill_value=0)

weekly_sentiment = (
    df[~df["is_media"]].groupby("sender")["sentiment_score"]
    .resample("W").mean()
    .unstack(level=0)
    .reindex(all_weeks)
    .ffill()
)

# Median response time per sender per week — keep as timedelta, then convert
_lat_raw = (
    df[df["response_time"].notna()]
    .groupby("sender")["response_time"]
    .resample("W").median()
    .unstack(level=0)
    .reindex(all_weeks)
)
weekly_latency = pd.DataFrame(index=_lat_raw.index)
for col in _lat_raw.columns:
    weekly_latency[col] = _lat_raw[col].dt.total_seconds() / 3600  # → hours
weekly_latency = weekly_latency.ffill()

# ---------------------------------------------------------------------------
# Flow / Dead week scoring
# ---------------------------------------------------------------------------

weekly_volume_total     = weekly_text + weekly_media
weekly_latency_combined = weekly_latency.mean(axis=1)       # avg across senders
weekly_sent_combined    = weekly_sentiment.mean(axis=1)

summary = pd.DataFrame({
    "volume":    weekly_volume_total,
    "latency_h": weekly_latency_combined,
    "sentiment": weekly_sent_combined,
}).dropna()

def _norm(s: pd.Series) -> pd.Series:
    r = s.max() - s.min()
    return (s - s.min()) / r if r > 0 else pd.Series(0.0, index=s.index)

summary["vol_n"]  = _norm(summary["volume"])
summary["lat_n"]  = _norm(summary["latency_h"])
summary["sent_n"] = _norm(summary["sentiment"])

# Flow  = high volume + fast replies + positive mood
# Dead  = low volume + slow replies
summary["flow_score"] = summary["vol_n"] + (1 - summary["lat_n"]) + summary["sent_n"]
summary["dead_score"] = (1 - summary["vol_n"]) + summary["lat_n"]

top_flow = summary.nlargest(3, "flow_score")
top_dead = summary.nlargest(3, "dead_score")

def _fmt_week(ts: pd.Timestamp) -> str:
    start = ts - pd.Timedelta(days=6)
    return f"{start.day} {start.strftime('%b %Y')}"

def _fmt_lat(hours: float) -> str:
    secs = hours * 3600
    if secs < 60:   return f"{secs:.0f} sec"
    if hours < 1:   return f"{hours * 60:.0f} min"
    return f"{hours:.1f} hr"

# ---------------------------------------------------------------------------
# Relationship Pulse report
# ---------------------------------------------------------------------------

SEP  = "=" * 62
SEP2 = "-" * 62

baseline = df.groupby("sender")["sentiment_score"].mean()
media_stats = df.groupby("sender")["is_media"].agg(["sum", "count"])

print(SEP)
print("  RELATIONSHIP PULSE REPORT")
print(SEP)
print()
print(f"  Total messages : {len(df):,}  (IG: {len(df_ig):,} across {len(ig_paths)} folder(s)  /  WA: {len(df_wa):,})")
print(f"  Date range     : {df.index.min().strftime('%d %b %Y')}  ->  {df.index.max().strftime('%d %b %Y')}")
print(f"  Weeks tracked  : {len(all_weeks)}")
print()

print(SEP2)
print("  MEDIA RATIO")
print(SEP2)
for sender, row in media_stats.iterrows():
    pct = 100 * row["sum"] / row["count"]
    print(f"  {sender:<10}  {pct:.1f}%  ({int(row['sum'])} / {int(row['count'])} messages)")
print()

print(SEP2)
print("  INITIATION RATE  (first message after 8+ hr gap)")
print(SEP2)
for sender, count in inits.items():
    pct = 100 * count / total_inits if total_inits else 0
    print(f"  {sender:<10}  {count:>3} sessions  ({pct:.0f}%)")
print()

print(SEP2)
print("  RESPONSE LATENCY  (overall median)")
print(SEP2)
for sender in [USER1, USER2]:
    if sender in overall_latency.index:
        label = _fmt_lat(overall_latency[sender].total_seconds() / 3600)
        print(f"  {sender:<10}  {label}")
print()

print(SEP2)
print("  SENTIMENT vs MESSAGE LENGTH  (Pearson r, text messages only)")
print(SEP2)
for sender, corr in corr_results.items():
    if   corr >  0.05: direction = "increases"
    elif corr < -0.05: direction = "decreases"
    else:              direction = "is independent of"
    strength = "strongly " if abs(corr) > 0.3 else "mildly " if abs(corr) > 0.1 else ""
    print(f"  {sender}'s positivity {strength}{direction} message length (r = {corr:+.3f})")
print()

print(SEP2)
print("  AVERAGE SENTIMENT SCORE  (text messages only)")
print(SEP2)
for sender, score in baseline.items():
    bar = "#" * int(abs(score) * 20)
    print(f"  {sender:<10}  {score:+.4f}  |{bar}")
print()

print(SEP2)
print("  TOP 3 FLOW WEEKS  (high volume + fast replies + positive vibes)")
print(SEP2)
for week, row in top_flow.iterrows():
    print(f"  Week of {_fmt_week(week):<14}  {int(row['volume']):>3} msgs   "
          f"reply {_fmt_lat(row['latency_h']):<8}  sentiment {row['sentiment']:+.3f}")
print()

print(SEP2)
print("  TOP 3 DEAD WEEKS  (low volume + slow replies)")
print(SEP2)
for week, row in top_dead.iterrows():
    print(f"  Week of {_fmt_week(week):<14}  {int(row['volume']):>3} msgs   "
          f"reply {_fmt_lat(row['latency_h'])}")
print()
print(SEP)
print()

# ---------------------------------------------------------------------------
# Dashboard  —  3-subplot dark theme
# ---------------------------------------------------------------------------

plt.style.use("dark_background")

FONT     = "DejaVu Sans"
BG       = "#121212"
GRID     = "#2a2a2a"
TICK_COL = "#888888"
C_USER1  = "#FF7F50"   # coral
C_USER2  = "#7FFFD4"   # aquamarine
C_TEXT   = "#5b8db8"   # steel blue — text volume layer
C_MEDIA  = "#c97b3f"   # amber — media volume layer

sender_colors = {USER1: C_USER1, USER2: C_USER2}

fig, (ax_vol, ax_lat, ax_sent) = plt.subplots(
    nrows=3, ncols=1,
    figsize=(15, 11),
    sharex=True,
    gridspec_kw={"height_ratios": [2, 1.5, 1.5], "hspace": 0.10},
)

fig.patch.set_facecolor(BG)
for ax in (ax_vol, ax_lat, ax_sent):
    ax.set_facecolor(BG)

fig.suptitle(
    "Instagram + WhatsApp  ·  Chat Analysis",
    fontsize=17, fontweight="bold", fontfamily=FONT,
    color="#e0e0e0", y=0.99,
)

# --- Top: stacked area — text vs media ---
ax_vol.stackplot(
    all_weeks,
    weekly_text.values,
    weekly_media.values,
    labels=["Text Messages", "Media Files"],
    colors=[C_TEXT, C_MEDIA],
    alpha=0.70,
)
total = weekly_text + weekly_media
ax_vol.plot(all_weeks, total.values, color="#e0e0e0", linewidth=1.8,
            marker="o", markersize=3, markerfacecolor=BG, markeredgewidth=1.1)
ax_vol.set_ylabel("Message Count", fontsize=10, fontfamily=FONT, color=TICK_COL)
ax_vol.set_title("Weekly Message Volume  —  Text vs Media",
                 fontsize=11, fontfamily=FONT, color="#cccccc", pad=8, loc="left")
ax_vol.legend(fontsize=8, frameon=False, loc="upper left", labelcolor="#cccccc")
ax_vol.tick_params(labelbottom=False, colors=TICK_COL)

# --- Middle: median response latency ---
for sender in weekly_latency.columns:
    smooth = weekly_latency[sender].rolling(window=3, min_periods=1).mean()
    color  = sender_colors.get(sender, "#888")
    ax_lat.plot(smooth.index, smooth.values, linewidth=2.0, label=sender,
                color=color, solid_capstyle="round")
    ax_lat.fill_between(smooth.index, smooth.values, alpha=0.12, color=color)

ax_lat.set_ylabel("Median Reply (hrs)", fontsize=10, fontfamily=FONT, color=TICK_COL)
ax_lat.set_title("Weekly Median Response Latency  (3-week rolling avg)",
                 fontsize=11, fontfamily=FONT, color="#cccccc", pad=8, loc="left")
ax_lat.legend(fontsize=8, frameon=False, loc="upper left", labelcolor="#cccccc")
ax_lat.tick_params(labelbottom=False, colors=TICK_COL)

# --- Bottom: smoothed sentiment ---
for sender in weekly_sentiment.columns:
    smooth = weekly_sentiment[sender].rolling(window=3, min_periods=1).mean()
    color  = sender_colors[sender]
    ax_sent.plot(smooth.index, smooth.values, linewidth=2.0, label=sender,
                 color=color, solid_capstyle="round")
    ax_sent.fill_between(smooth.index, smooth.values, alpha=0.15, color=color)

ax_sent.axhline(0, color="#555555", linewidth=1.0, linestyle="--", zorder=1)
ax_sent.text(all_weeks[0], 0.03,  "  positive", fontsize=7, color="#555", va="bottom")
ax_sent.text(all_weeks[0], -0.03, "  negative", fontsize=7, color="#555", va="top")
ax_sent.set_ylabel("Avg Compound Score", fontsize=10, fontfamily=FONT, color=TICK_COL)
ax_sent.set_title("Weekly Avg VADER Sentiment  (text only, 3-week rolling avg)",
                  fontsize=11, fontfamily=FONT, color="#cccccc", pad=8, loc="left")
ax_sent.set_ylim(-0.75, 0.75)
ax_sent.legend(fontsize=8, frameon=False, loc="upper left", labelcolor="#cccccc")
ax_sent.tick_params(colors=TICK_COL)

# --- Annotate Flow / Dead weeks on volume chart ---
for week in top_flow.index:
    ax_vol.axvline(week, color=C_USER2, linewidth=0.8, alpha=0.4, linestyle="--")
for week in top_dead.index:
    ax_vol.axvline(week, color="#e63946", linewidth=0.8, alpha=0.4, linestyle=":")

# --- Shared x-axis ---
ax_sent.xaxis.set_major_locator(mdates.MonthLocator())
ax_sent.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
plt.setp(ax_sent.xaxis.get_majorticklabels(),
         rotation=0, ha="center", fontsize=9, fontfamily=FONT, color=TICK_COL)
ax_sent.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.MO))

for ax in (ax_vol, ax_lat, ax_sent):
    ax.grid(which="minor", axis="x", linestyle=":", linewidth=0.4, color=GRID)
    ax.grid(which="major", axis="x", linestyle="-", linewidth=0.6, color=GRID)
    ax.grid(which="major", axis="y", linestyle="-", linewidth=0.5, color=GRID)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)

plt.tight_layout(rect=[0, 0, 1, 0.97])
_buf = BytesIO(); fig.savefig(_buf, format="png", dpi=150, bbox_inches="tight", facecolor=BG); _fig_bufs.append(_buf)
plt.show()

# ===========================================================================
# TOPIC MODELING  —  TF-IDF + Bigrams + Word Clouds
# ===========================================================================

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from wordcloud import WordCloud
import numpy as np

# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------

# Extended stopword list: standard English + chat filler + WhatsApp file
# metadata strings that bleed through even after _is_media filtering
_CHAT_STOPWORDS = (
    "the is at a an and or but in on to of for with it this that be was"
    " are have has had he she we you i me my your we'll i'm you're they"
    " their there so do don't im its just like lol haha ok okay yeah yea"
    " yep no not ur u r gonna wanna got get go can will would could should"
    " know think also really one thing time back cause cuz tho tho la la"
    " ah oh eh hmm mm na still also even then now let did come see said"
    " good well gonna wanna already always never ever only much more less"
    " about actually basically literally media omitted attachment sent image"
    " reacted message your our what when where how who which"
    # WhatsApp export artefacts (voice notes, stickers, images)
    " file attached img jpg jpeg png webp stk gif mp4 pdf doc ptt opus"
    # Names — added dynamically from config below
    # Generic single-word chat filler that survives the base stoplist
    " too yes all from tell take thanks sure don bruh right"
).split()

_STOPWORD_SET = set(_CHAT_STOPWORDS) | {USER1.lower(), USER2.lower()}

_CLEAN_RE = re.compile(r"[^a-z\s]")   # keep only lowercase letters + spaces

def preprocess(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _CLEAN_RE.sub(" ", text)
    tokens = [w for w in text.split() if w not in _STOPWORD_SET and len(w) > 2]
    return " ".join(tokens)

# Work from the flat df (reset index so timestamp is a column again)
df_flat = df.reset_index()

df_flat["clean"] = df_flat["message"].where(~df_flat["is_media"], other="").apply(preprocess)

# ---------------------------------------------------------------------------
# Period splits
# ---------------------------------------------------------------------------

flow_start    = pd.Timestamp(FLOW_START)
flow_end      = pd.Timestamp(FLOW_END)
revival_start = pd.Timestamp(REVIVAL_START)

df_flow    = df_flat[(df_flat["timestamp"] >= flow_start)    & (df_flat["timestamp"] <= flow_end)]
df_revival = df_flat[ df_flat["timestamp"] >= revival_start]

# ---------------------------------------------------------------------------
# TF-IDF: top 15 terms per period per sender
# ---------------------------------------------------------------------------

def top_tfidf(corpus: list[str], n: int = 15) -> list[tuple[str, float]]:
    corpus = [d for d in corpus if d.strip()]
    if not corpus:
        return []
    vec   = TfidfVectorizer(max_features=500, ngram_range=(1, 1))
    mat   = vec.fit_transform(corpus)
    scores = mat.mean(axis=0).A1
    terms  = vec.get_feature_names_out()
    ranked = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)
    return ranked[:n]

tfidf_results: dict[str, dict[str, list]] = {}
for period_label, period_df in [("flow", df_flow), ("revival", df_revival)]:
    tfidf_results[period_label] = {}
    for sender in [USER1, USER2]:
        corpus = period_df[period_df["sender"] == sender]["clean"].tolist()
        tfidf_results[period_label][sender] = top_tfidf(corpus)

SEP2 = "-" * 62
print(SEP2)
print("  TF-IDF: TOP 15 TERMS BY PERIOD AND SENDER")
print(SEP2)
for period_label in ("flow", "revival"):
    label = "FLOW (Nov–Dec 2025)" if period_label == "flow" else "REVIVAL (May 2026+)"
    print(f"\n  [{label}]")
    for sender in [USER1, USER2]:
        terms = [t for t, _ in tfidf_results[period_label][sender]]
        print(f"    {sender:<8}: {', '.join(terms)}")

# ---------------------------------------------------------------------------
# Bigrams: top 5 two-word phrases per period
# ---------------------------------------------------------------------------

def top_bigrams(corpus: list[str], n: int = 5) -> list[tuple[str, int]]:
    corpus = [d for d in corpus if d.strip()]
    if not corpus:
        return []
    vec    = CountVectorizer(ngram_range=(2, 2), max_features=200)
    mat    = vec.fit_transform(corpus)
    counts = mat.sum(axis=0).A1
    terms  = vec.get_feature_names_out()
    ranked = sorted(zip(terms, counts), key=lambda x: x[1], reverse=True)
    return ranked[:n]

print(f"\n{SEP2}")
print("  TOP 5 BIGRAMS BY PERIOD")
print(SEP2)
for period_label, period_df in [("flow", df_flow), ("revival", df_revival)]:
    label  = "FLOW (Nov–Dec 2025)" if period_label == "flow" else "REVIVAL (May 2026+)"
    corpus = period_df["clean"].tolist()
    bigrams = top_bigrams(corpus)
    terms   = [f'"{b}" ({c}x)' for b, c in bigrams]
    print(f"  {label}: {', '.join(terms)}")

# ---------------------------------------------------------------------------
# Comparative plain-English summary
# ---------------------------------------------------------------------------

flow_u1_terms = [t for t, _ in tfidf_results["flow"][USER1]][:5]
flow_u2_terms = [t for t, _ in tfidf_results["flow"][USER2]][:5]
rev_u1_terms  = [t for t, _ in tfidf_results["revival"][USER1]][:5]
rev_u2_terms  = [t for t, _ in tfidf_results["revival"][USER2]][:5]

print(f"\n{SEP2}")
print("  TOPIC SHIFT SUMMARY")
print(SEP2)
print(f"  During the Flow phase ({FLOW_START[:7]} – {FLOW_END[:7]}), {USER1}'s dominant topics were")
print(f"    [{', '.join(flow_u1_terms)}]")
print(f"  while {USER2}'s were [{', '.join(flow_u2_terms)}].")
print()
print(f"  In the Revival phase ({REVIVAL_START[:7]}+), {USER1} shifted to")
print(f"    [{', '.join(rev_u1_terms)}]")
print(f"  and {USER2} to [{', '.join(rev_u2_terms)}].")
print()

# ---------------------------------------------------------------------------
# Word Cloud figure  —  dark theme, two panels
# ---------------------------------------------------------------------------

def _build_freq(tfidf_list: list[tuple[str, float]]) -> dict[str, float]:
    return {term: score for term, score in tfidf_list}

wc_kwargs = dict(
    background_color="#121212",
    width=800, height=400,
    max_words=80,
    prefer_horizontal=0.85,
    colormap="plasma",
)

fig_wc, (ax_wc1, ax_wc2) = plt.subplots(1, 2, figsize=(16, 6))
fig_wc.patch.set_facecolor("#121212")

for ax, period_label, title in [
    (ax_wc1, "flow",    "The Peak Flow Topics\n(Nov – Dec 2025)"),
    (ax_wc2, "revival", "The May Revival Topics\n(May 2026+)"),
]:
    # Merge both senders' scores for the combined cloud
    combined: dict[str, float] = {}
    for sender in [USER1, USER2]:
        for term, score in tfidf_results[period_label][sender]:
            combined[term] = combined.get(term, 0) + score

    if combined:
        wc = WordCloud(**wc_kwargs).generate_from_frequencies(combined)
        ax.imshow(wc, interpolation="bilinear")
    ax.set_title(title, color="#e0e0e0", fontsize=13, fontweight="bold", pad=10)
    ax.axis("off")
    ax.set_facecolor("#121212")

plt.suptitle("Topic Analysis  ·  Flow vs Revival", color="#e0e0e0",
             fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
_buf2 = BytesIO(); fig_wc.savefig(_buf2, format="png", dpi=150, bbox_inches="tight", facecolor="#121212"); _fig_bufs.append(_buf2)
plt.show()

# ===========================================================================
# HTML REPORT
# ===========================================================================

sys.stdout = sys.__stdout__

OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

def _b64(buf: BytesIO) -> str:
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

text_content = _text_buf.getvalue()
dashboard_b64, wordcloud_b64 = _b64(_fig_bufs[0]), _b64(_fig_bufs[1])
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
html_path = OUTPUT_DIR / f"report_{timestamp}.html"

html_report = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Chat Analysis Report — {datetime.now().strftime("%d %b %Y")}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #121212; color: #e0e0e0; font-family: 'Courier New', monospace;
          max-width: 1200px; margin: 0 auto; padding: 2.5em 2em; }}
  h1 {{ color: #7FFFD4; font-size: 1.6em; margin-bottom: 0.2em; }}
  .meta {{ color: #666; font-size: 0.8em; margin-bottom: 2.5em; }}
  h2 {{ color: #FF7F50; font-size: 1.1em; margin: 2em 0 0.8em;
        border-bottom: 1px solid #2a2a2a; padding-bottom: 0.4em; }}
  pre {{ background: #1a1a1a; border: 1px solid #2a2a2a; border-radius: 6px;
         padding: 1.5em; white-space: pre-wrap; font-size: 0.82em;
         line-height: 1.6; color: #ccc; overflow-x: auto; }}
  img {{ width: 100%; border-radius: 8px; margin: 0.5em 0 1em;
         border: 1px solid #2a2a2a; display: block; }}
</style>
</head>
<body>
<h1>Chat Analysis Report</h1>
<p class="meta">Generated {datetime.now().strftime("%d %b %Y at %H:%M")}</p>

<h2>Terminal Output</h2>
<pre>{text_content.replace("<", "&lt;").replace(">", "&gt;")}</pre>

<h2>Dashboard — Volume · Latency · Sentiment</h2>
<img src="data:image/png;base64,{dashboard_b64}" alt="Dashboard">

<h2>Topic Word Clouds — Flow vs Revival</h2>
<img src="data:image/png;base64,{wordcloud_b64}" alt="Word Clouds">

</body>
</html>"""

html_path.write_text(html_report, encoding="utf-8")
print(f"Report saved: {html_path}")
