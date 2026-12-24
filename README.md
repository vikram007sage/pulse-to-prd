# PulseToPRD

[Read my case study](https://pulse-aryanrajak.vercel.app/case.html) · [Try Pulse](https://pulse-aryanrajak.vercel.app/) · [See the examples I tried](https://pulse-aryanrajak.vercel.app/case.html#examples)

I built Pulse to help product teams find problems in app reviews and decide what to investigate. Pick the comments that describe the same problem, pull out the useful sentences and write a short product brief. The review IDs travel with the brief so someone else can check the evidence.

## Try it with your own app

1. Paste a Google Play or Apple App Store link. Pulse requests up to 150 reviews from India. The store can return only a handful. It may omit older comments or the ones displayed first on the store page.
2. To include specific reviews, paste one per line with its star rating or upload a [CSV](web/example.csv). Use up to 450 reviews in English or Romanized Hindi. Pulse removes duplicates and assigns IDs within each import.
3. Describe the problem or leave the question empty to browse. Select the comments that belong together. **Summarize evidence** picks up to three original sentences. Add what to verify, a proposed change, an acceptance criterion and a measure of success. Preview and download the PRD as Markdown. You can also save unfinished notes.

Use public or de-identified text. Pulse processes the reviews on the server without a review database. Drafting is optional. Supported browsers can run a model on the device. You can also send selected excerpts directly to Groq with your own key. The draft goes to Pulse for citation checks. Source summaries work without either option.

## The Facebook search I got wrong

I searched for “app issues in playback, or glitches.” The first result praised the app. The search gave too much weight to generic words, and my old classifier saw “fee” inside “feed.”

I saved a second sample of 14 reviews. The old search returned two unrelated compliments. The new filter rejected both. A [separate test](tests/test_public.py) adds two complaints about freezing and full-screen video to make sure relevant comments still appear. This test covers a particular failure. Other wording can still confuse the system.

## Trying other apps

I searched 141 Google Maps reviews for “wrong directions”. The first version kept 12 reviews including complaints about the voice. Keeping the condition near the subject narrowed it to two reports of inaccurate directions. That rule has a cost. In 133 Uber reviews it missed a driver cancellation because the reviewer never said “ride”. Try a single word when a longer query comes up empty.

[See how I chose what to keep](https://pulse-aryanrajak.vercel.app/case.html#field). Store samples change. The [offline tests](tests/test_public.py) use short examples so you can repeat the checks without store access.

## How it works

- [Import](data/fetch_real_reviews.py) keeps short comments and requests one Google Play batch or up to three Apple pages. The search uses the returned sample only.
- [Retrieval](src/hybrid_retriever.py) combines BM25 with word and character TF-IDF by reciprocal rank fusion. [Topic matching](src/relevance.py) checks each review using a small phrase dictionary, including Hinglish. It can miss unfamiliar synonyms.
- [Triage](src/triage_engine.py) flags possible sarcasm and language about leaving. Stage weights are my assumptions. Scores describe up to eight displayed results, not the prevalence of a problem across an app.
- [TextRank](src/extractive.py) selects sentences. [The endpoint](api/pulse.py) screens incoming instructions and checks model citations. A valid ID cannot guarantee a correct interpretation.

## Reproduce the checks

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python build_web.py
python serve.py
~~~

Open http://127.0.0.1:8765. The [tests](tests) use fixtures and need no key. The [historical evaluation](evals/offline.json) used 18 questions written for the original 450 reviews. Hybrid search found 18 target IDs in the first five, word search 17. These are development checks on that snapshot. A fresh import will assign different IDs.

For the separate Streamlit workbench, run `python data/fetch_real_reviews.py` then `python -m streamlit run app.py`. The optional Groq workflow there needs a local key. Keep secrets out of Git.

For Vercel, copy the contents of web/ to the deployment root alongside api/pulse.py, src/, data/__init__.py and data/fetch_real_reviews.py. Use Python 3.12 and server-requirements.txt as requirements.txt. Only enable hosted generation after configuring provider access and usage controls. Set GROQ_API_KEY server-side or PULSE_GATEWAY_ENABLED=1 with Vercel OIDC and eligible credits.


## Release checks

Run `python -m unittest discover -s tests` from this directory. Use full HTTPS store links. Imports are samples. Check cited reviews before relying on a brief. Include `vercel.json` at the deployment root for the browser headers.

### Synthetic review checks

Run `python evals/pulse-scenarios.py`. The first 12 authored scenarios missed a missing OTP and a stuttering clip. After revising the vocabulary and preserving negation, the expanded 16-case set returned only the expected evidence, including abstentions. These cases guided the fix and cannot estimate accuracy on new reviews. They do not test store coverage or AI generation. See [individual cases](evals/pulse-scenarios.json).
