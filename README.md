# PulseToPRD

[Open the app](https://pulse-aryanrajak.vercel.app/) · [See the code behind a match](https://pulse-aryanrajak.vercel.app/#engine)

A customer writes “paisa kat gaya.” Another writes “money was deducted.” If I search for the exact words in the first message, I miss the second. And if I ask an AI to summarize everything at once, I have to go back and check where its claims came from.

I built Pulse so I could start with a question, read the strongest matches side by side and take a short, sourced decision into a product discussion. — Aryan Rajak

## Try the failure that led to the project

Choose **Try an example** and press **Find reviews**. The six fictional inputs include two payment problems, one sarcastic delivery review and a fake instruction. The Hinglish query finds both payment reports. The word-only baseline finds neither. Open **Why this match?** for the ranks.

Select both payment reports, then **Summarize evidence**. One customer says the bank deducted money. Another says support cannot find the order. Before proposing a refund button, I would check whether both systems agree on the transaction state. I would track duplicate debits per pending transaction alongside completed retries. Those are proposed checks, not measured improvements.

Try **Late delivery** to see the sarcasm flag. Try **lunar rover telemetry** to see Pulse decline a question.

## Use your app

- Paste an Apple App Store or Google Play listing. The importer requests recent public reviews from the India storefront. It can return fewer than 50 or none. Store feeds and response formats can change.
- Or paste one review per line starting with its rating. A [CSV like this one](web/example.csv) works for any app or region. Use up to 450 reviews in English or Romanized Hindi. Exact duplicate text is collapsed.
- Leave the question blank to see words in lower-rated reviews. Click one to search. Export a CSV, or choose supporting records and download a Markdown decision brief. IDs belong to this import. Keep the CSV alongside the brief.

Use public or de-identified feedback. The Python endpoint processes text in memory. Pulse has no review database. A local browser model, when available, can propose a change. The browser sends the draft back for checks. Optional Groq generation sends the question and selected excerpts directly to Groq using your own key. The key stays out of Pulse's API. Hosted generation requires a configured provider.

## What the code actually checks

| Question | Implementation | Limitation |
|---|---|---|
| Can it find different wording? | [Hinglish expansion, BM25, word and character TF-IDF, reciprocal rank fusion](src/hybrid_retriever.py) | A small phrase dictionary misses unfamiliar expressions. |
| Is “superfast” praise? | [Sarcasm and leaving cues](src/triage_engine.py) combine rating and phrase rules. | One star alone says nothing about whether someone left. |
| What should I inspect first? | Count × max(0.5, 5 − mean stars) × stage weight. Three one-star payment reports score 19.2. | These are assumptions applied to the selected search results. |
| Can a model make up REV-999? | [CitationVerifier](src/triage_engine.py) checks IDs, long quotes and common population claims. | A valid citation can still be misinterpreted. |
| Can I ask about an unrelated feature? | The [evidence check](src/hybrid_retriever.py) runs before generation. | Overlapping words can still mislead it. |
| Can a review give the AI orders? | [Screening](api/pulse.py) removes known spam and instruction patterns before indexing. | Rules cannot catch every attempt. |

[TextRank](src/extractive.py) ranks sentences by similarity to the question and to other sentences, penalizing repetition. It returns the source wording with IDs. Generative drafting is a separate step. Review every proposal before acting.

## Reproduce the checks

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python build_web.py
python serve.py
~~~

Open http://127.0.0.1:8765. The [15 tests](tests) use fixtures and need no key. The [historical evaluation](evals/offline.json) used 18 questions written for the original 450 reviews. Hybrid search found 18 target IDs in the first five, word search 17. These are development checks on that snapshot. A fresh import will assign different IDs.

For the separate Streamlit workbench, run `python data/fetch_real_reviews.py` then `python -m streamlit run app.py`. The optional Groq workflow there needs a local key. Keep secrets out of Git.

For Vercel, copy the contents of web/ to the deployment root alongside api/pulse.py, src/, data/__init__.py and data/fetch_real_reviews.py. Use Python 3.12 and server-requirements.txt as requirements.txt. Only enable hosted generation after configuring provider access and usage controls. Set GROQ_API_KEY server-side or PULSE_GATEWAY_ENABLED=1 with Vercel OIDC and eligible credits.
