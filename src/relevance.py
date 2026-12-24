"""Require evidence in each review, independently of star rating or app metadata."""
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from src.hybrid_retriever import HINGLISH_BRIDGES

# Small, auditable vocabulary. Expand for retrieval, require a real mention for display.
GROUPS = {
    "playback": "video videos clip clips playback reels reel autoplay buffering buffers fullscreen",
    "glitch": "glitches glitchy freezes freeze froze frozen freezing crashing crash crashed crashes hangs hanging stuck bugs bug stutter stuttering stuttered stutters laggy lag reset resets restarting restarts",
    "login": "logins signin otp verification",
    "payment": "payments debit debited deducted paid transaction transactions upi",
    "refund": "refunds refunded reimbursement",
    "delivery": "delivered deliveries",
    "delay": "late delayed delays",
    "ads": "advert ad adverts advertising advertisements advertisement",
    "subscription": "subscriptions subscribed",
    "notifications": "notification alerts",
    "wrong": "inaccurate incorrect erroneous",
    "excess": "excessive constant constantly nonstop frequent frequently endless",
    "depleted": "drain drains draining depleted depletes",
    "failed": "fails fail failing failure failures",
    "cancel": "cancelled canceled cancelling canceling cancellation cancellations cancels",
}
ALIASES={word:k for k,v in GROUPS.items() for word in [k,*v.split()]}
IGNORE = ENGLISH_STOP_WORDS | set("app apps application issue issues users people customers complaints customer problem problems reports reporting reviews review saying common experience experiences getting using use tell bad good great nice best worst store recent latest happening working work fix please".split())

def words(text):
    text=re.sub(r"\bfull[\s-]+screen\b","fullscreen",text.lower())
    text=re.sub(r"\b(?:log|sign)[ -]in\b","login",text)
    text=re.sub(r"\bway off\b","wrong",text)
    text=re.sub(r"\b(too (many|much|often)|so many|a lot of|lots of|every(?: (?:few|\d+))?)\b","excess",text)
    text=re.sub(r"\brun(?:ning|s)? out of\b","depleted",text)
    # Preserve negation before removing common words. "received" alone is positive.
    text=re.sub(r"\b(?:not|never|haven't|hasn't|didn't|did not|haven’t|hasn’t|didn’t)\s+(?:been\s+)?(?:receiv(?:e|ed|ing)|arriv(?:e|ed|ing)|deliver(?:ed)?|come|came|sent|send|get|got)\b","undelivered",text)
    text=re.sub(r"\bno\s+(?=(?:otp|verification code|confirmation code|passcode)\b)","undelivered ",text)
    text=re.sub(r"\b(?:verification code|confirmation code|one[- ]time (?:password|code)|passcode)\b","otp",text)
    return set(re.findall(r"[a-z0-9]{2,}",text))-IGNORE

def concepts(text):
    def root(w):
        singular=w[:-1] if len(w)>3 and w.endswith("s") and not w.endswith(("ss","us","is")) else w
        return ALIASES.get(w,ALIASES.get(singular,singular))
    return {root(w) for w in words(text)}

def search_terms(question):
    keys=concepts(question)
    bridges=[v for phrase,v in HINGLISH_BRIDGES.items() if phrase in question.lower()]
    if bridges:
        keys.update(concepts(" ".join(bridges)))
    terms=set(keys)
    # The index sees raw review text, so include spelling variants before
    # filtering the candidate windows using normalized concepts.
    if "login" in keys:
        terms.update(("code","passcode","password"))
    for key in keys:
        terms.update(GROUPS.get(key,"").split())
    if re.search(r"\bnot working\b",question,re.I):
        keys.add("failed")
        terms.add("failed")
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
    """Check each alternative independently. A shared noun alone is weak evidence."""
    alternatives=re.split(r"\bor\b",question,flags=re.I)
    if len(alternatives)>1:
        return any(matches(q,search_terms(q)[0],text) for q in alternatives if q.strip())
    lower=text.lower()
    if any(p in question.lower() for p in ("paisa kat gaya","paise kat gaye","wapas nahi")):
        return bool(concepts(text) & {"payment","refund","paisa","paise"})
    # Keep conditions close to their subjects, even in long, multi-issue reviews.
    required=keys-{"new","update"}
    if any(phrase in question.lower() for phrase in HINGLISH_BRIDGES):
        return bool(required & concepts(text))
    if not required:
        required=keys
    if not required:
        return False
    for sentence in re.split(r"[.?!;\n]",lower):
        tokens=sentence.split()
        for start in range(0,max(1,len(tokens)-15),6):
            window=" ".join(tokens[start:start+21])
            found=concepts(window)
            if re.search(r"\b(?:won.t|can.t|doesn.t|unable to|not working|no longer works)\b",window):
                found.add("failed")
            if "playback" in required and ("playback" in question.lower() or required & {"glitch","failed"}):
                if not playback_problem(window,True):
                    continue
            if required <= found:
                return True
    return False
