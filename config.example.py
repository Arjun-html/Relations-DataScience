# Copy this file to config.py and fill in your real values.
# config.py is gitignored — it never leaves your machine.

# Your name as it appears in the chat exports
USER1 = "Alice"

# The other person's name
USER2 = "Bob"

# Every display-name variant USER2 uses across Instagram accounts / WhatsApp.
# The first entry should match USER2 exactly.
USER2_ALIASES = [
    "Bob",
    "Bob Smith (pottery)",   # WhatsApp contact name
    "some_instagram_handle",  # secondary IG account display name
]

# Path to the WhatsApp export .txt file, relative to the project root.
WHATSAPP_PATH = "WhatsApp Chat with Bob/WhatsApp Chat with Bob.txt"

# Analysis period boundaries (ISO date strings).
# FLOW: the peak-activity window you want to analyse.
# REVIVAL: the start of a later activity window.
FLOW_START    = "2025-11-01"
FLOW_END      = "2025-12-31"
REVIVAL_START = "2026-05-01"

# System prompt injected into every fine-tuning example.
# Describe USER1's texting persona — voice, style, tone.
SYSTEM_PROMPT = (
    "You are [Name], a [role/background]. "
    "You text in [style — e.g. lowercase, casual shorthand]. "
    "You value [traits — e.g. brevity, logic]. "
    "You are [personality — e.g. friendly, occasionally sarcastic]. "
    "You never use formal punctuation in casual messages."
)
