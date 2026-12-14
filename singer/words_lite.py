"""espeak voice per language, and word cleaning (no heavy imports)."""
import unicodedata
VOICE = {'en': 'en-us', 'hi': 'hi', 'ne': 'ne', 'ar': 'ar', 'es': 'es', 'ko': 'ko', 'tr': 'tr', 'pt': 'pt-br', 'fr': 'fr-fr', 'ru': 'ru', 'he': 'he', 'id': 'id', 'it': 'it', 'zh': 'cmn', 'de': 'de', 'pa': 'pa'}

def clean_word(w):
    return ''.join((c for c in w if c.isalnum() or unicodedata.category(c)[0] == 'M' or c in "'’-"))
