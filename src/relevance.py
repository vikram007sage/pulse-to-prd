"""Require evidence in each review, independently of star rating or app metadata."""
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from src.hybrid_retriever import HINGLISH_BRIDGES

# Small, auditable vocabulary. Expand for retrieval, require a real mention for display.
GROUPS = {
    "playback": "video videos playback reels reel autoplay buffering buffers fullscreen",
    "glitch": "glitches glitchy freezes freeze froze frozen freezing crashing crash crashed crashes hangs hanging stuck bugs bug stutters laggy lag reset resets restarting restarts",
    "login": "logins signin otp verification",
    "payment": "payments debit debited deducted paid transaction transactions upi",
    "refund": "refunds refunded reimbursement",
    "delivery": "delivered deliveries",
    "delay": "late delayed delays",
    "ads": "advert ad adverts advertising advertisements advertisement",
    "subscription": "subscriptions subscribed",
    "notifications": "notification alerts",
    "failed": "fails fail failing failure failures",
    "cancel": "cancelled canceled cancelling cancellation",
}
ALIASES={word:k for k,v in GROUPS.items() for word in [k,*v.split()]}
IGNORE = ENGLISH_STOP_WORDS | set("app apps application issue issues users people customers complaints customer problem problems reports reporting reviews review saying common experience experiences getting using use tell bad good great nice best worst facebook google play store recent latest happening wrong working work fix please".split())
WEAK={"failed","error","errors","broken","glitch","update","updates","new","missing","slow"}

def words(text):
    text=re.sub(r"\bfull[\s-]+screen\b","fullscreen",text.lower())
    text=re.sub(r"\b(?:log|sign)[ -]in\b","login",text)
    return set(re.findall(r"[a-z0-9]{2,}",text))-IGNORE

def concepts(text):
    return {ALIASES.get(w,w) for w in words(text)}

def search_terms(question):
    keys=concepts(question)
    bridges=[v for phrase,v in HINGLISH_BRIDGES.items() if phrase in question.lower()]
    if bridges:
        keys.update(concepts(" ".join(bridges)))
    terms=set(keys)
    for key in keys:
        terms.update(GROUPS.get(key,"").split())
    return keys," ".join(sorted(terms))

def playback_problem(sentence, require_problem):
    """Keep presentation, sound and stability complaints distinct from video moderation."""
    topics = concepts(sentence)
    if "playback" not in topics:
        return False
    quality = re.search(r"\b(blurry|pixelated|grainy|not clear|poor quality|low quality|out of sync|no sound|muted|distorted|black screen|blank screen)\b", sentence)
    if quality or "glitch" in topics:
        return True
    viewing = re.search(r"\b(playback|play(?:ing)?|watch(?:ing)?|full[ -]?screen|buffer\w*|loading|sound|audio|stops?|paus\w*|won.t load)\b", sentence)
    negative = re.search(r"\b(no longer|can.t|cannot|won.t|doesn.t|not|never|unable|stops?|black|buffer\w*|broken|error|issues?|problems?|fail\w*)\b", sentence)
    return bool(viewing and (not require_problem or negative))


def matches(question,keys,text):
    found=concepts(text)&keys
    if any(x in question.lower() for x in ("paisa kat gaya","paise kat gaye","wapas nahi")):
        return bool(concepts(text) & {"payment","refund","paisa","paise"})
    if not found:
        return False
    # "login failed" should never match merely because a payment failed.
    specific=keys-WEAK
    if specific and not found & specific and not re.search(r"\bor\b",question,re.I):
        return False
    if "playback" in keys and "playback" not in found:
        return "glitch" in found and "glitch" in keys and bool(re.search(r"\bor\b",question,re.I))
    if "playback" in found and ("playback" in question.lower() or keys & {"glitch","failed"}):
        # A mention of posting a video is different from a failure while watching one.
        return any(playback_problem(s,keys & {"glitch","failed"})
                   for s in re.split(r"[.?!\n]",text.lower()))
    if len(specific)>=3 and not any(x in question.lower() for x in HINGLISH_BRIDGES) and not re.search(r"\bor\b",question,re.I):
        return len(found)>=2
    return True
