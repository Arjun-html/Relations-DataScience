# Relations-DataScience
a data-science approach to analyzing a past relationship-

I was going through my old texts with a *friend*, and as the thought always comes along, it came again- where did it all go wrong?

Well I think I have matured enough since highschool to not have hard feelings... but also grown in my technical abilities- thus a fun data science project.

---

so I pulled the Instagram DMs, both accounts she used, and the WhatsApp export — merged them into one chronological dataframe, deduplicated the overlaps, and ended up with 6,913 messages across 32 weeks. then I ran VADER sentiment scoring on every text (media rows get filtered out — you can't really score a sticker, or wait a minute...), computed who initiated conversations more, who replied faster, how message length moved with mood, and built a composite "flow score" and "dead score" per week to find the peaks and the troughs. slapped it all into a dark-theme matplotlib dashboard — volume, latency, sentiment, three subplots — and ran TF-IDF topic modeling to see what we were actually talking about, period by period (phew...).

the code saves everything to a self-contained HTML report in `output/`. open it in a browser. it looks good.

---

the findings were interesting, Id say?

initiation was almost exactly 50/50 — 68 sessions to 65 (a "session" being the first message after 8+ hours of silence). game theory would say neither player was willing to show their hand first. I'm not sure if that's healthy or just two equally stubborn people in a standoff. probably both?

peak week was mid-December 2025. 867 messages in seven days, response latency hovering around zero seconds. I don't know what we were talking about but clearly it was worth staying up for. the topic model says "dark humour", "after exam", "merry christmas" — so finals season and wonderful christmastime, apparently, was when we were most alive.

then April 2026. zero messages some weeks. most of it was my fault, now that I start to remember...
median response latency: 103 hours. the sentiment score technically stayed positive throughout (VADER is a blunt instrument — it sees "good" and "nice" and calls it a win), but the signal there isn't the positivity, it's the silence that the positivity can't mask.

the revival phase started May 2026. topics shifted to "central lib", "main lib", "after lunch". very logistical. the kind of conversation where you're both being careful.

---

if you want to run it on your own data —

```bash
git clone https://github.com/Arjun-html/Relations-DataScience
pip install -r requirements.txt
cp config.example.py config.py    # fill in your names, paths, date ranges
python parse_instagram_chat.py
```

`config.py` is gitignored. your names, her (or his ) name, the folder paths — none of it leaves your machine. the repo only has the code.

---

the next step is the part I'm still building: taking those 6,913 messages and fine-tuning a small LLM on my half of the conversation — the way I text, the shorthand, the cadence, the specific kind of dry that apparently takes years to develop — and building a co-pilot that suggests replies. not a bot. just a mirror, to see if the pattern can be reconstructed from the data, and what that says about how much of "how I talk to someone" is actually just *habit*.

I don't know what the answer is yet... but I'm an engineering major, so I get a pass.
