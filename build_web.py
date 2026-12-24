"""Extract the running code for the project page. Source links follow line changes."""
import json
from pathlib import Path

base=Path(__file__).parent
items=[
("07   Why did the search confuse quiet directions with wrong directions?",
 "I used to ignore the word wrong. Now Pulse checks that the subject and the condition appear close together. A short window can still miss a complaint split across sentences.",
 "src/relevance.py","for sentence in re.split",7),
("08   Which sentence ends up in my PRD?",
 "A review can cover several problems. I check each sentence against the question before ranking it. The summary keeps the original wording and the ID.",
 "src/extractive.py","candidates = [",5),
("09   What if three reviews repeat the same thing?",
 "TextRank gives more weight to sentences similar to others in the selection. After picking a sentence I lower the scores of near duplicates and skip the rest of that review.",
 "src/extractive.py","scores = .7",9),
("01   Why does a Hinglish search find an English complaint?",
 "I expand common phrases such as paisa kat gaya into payment terms. BM25 ranks word matches. TF-IDF compares words and pieces of words. Reciprocal rank fusion combines the two lists. Each match shows its position against word-only search.",
 "src/hybrid_retriever.py","rrf_bm25 = np.where",3),
("02   Can “superfast” mean the opposite?",
 "A one-star review saying wah kya superfast after a 55-minute wait gets a sarcasm flag. A separate check looks for language about leaving. Neither flag establishes that the person stopped using the app.",
 "src/triage_engine.py","is_sarcastic = any",10),
("03   Which complaint should I read first?",
 "Three payment reports averaging one star score 3 × 4 × 1.6 = 19.2. The payment weight is a judgment call. Volume counts matches, not unique customers.",
 "src/triage_engine.py","rating_drop_severity = max",3),
("04   What if the model cites a review that doesn’t exist?",
 "The verifier checks review IDs and quoted text against the retrieved records. It flags broad percentage claims. A valid ID alone cannot prove the model’s interpretation.",
 "src/triage_engine.py","line_rids = cls.REV_ID_PATTERN",3),
("05   What happens when nothing matches?",
 "When every candidate fails the topic check, Pulse leaves the brief empty. Try searching for lunar rover telemetry in the example.",
 "api/pulse.py","relevant = [h for h",3),
("06   What if a review tells the AI to ignore its instructions?",
 "The sixth example contains a fake instruction. The filter sets it aside before indexing. Rules catch known patterns and can miss new wording.",
 "api/pulse.py",'blocked = [r["review_id"]',4)]
snippets=[]
for title,desc,file,start,length in items:
    lines=(base/file).read_text('utf8').splitlines()
    i=next(i for i,line in enumerate(lines) if start in line)
    import textwrap
    snippets.append([title,desc,file,i+1,textwrap.dedent('\n'.join(lines[i:i+length]))])
web=base/'web'
(web/'snippets.js').write_text('const snippets='+json.dumps(snippets,indent=2)+';\nconst example='+json.dumps((web/'example.csv').read_text('utf8'))+';\n',encoding='utf8')
