# PulseToPRD

[Search the inbox](https://pulse-aryanrajak.vercel.app/) · [Inspect the retrieval checks](evals/offline.json)

A PhonePe reviewer retried a pending payment and reported being charged twice. Should the product team change the retry button? One account is a reason to investigate. It cannot tell us how often the failure occurs.

Aryan Rajak built a review search engine, a triage workbench and a brief exporter. The product decision stays with the PM. The Python pipeline combines BM25 and text similarity, checks for weak matches and can optionally send selected review context to Groq. Search works without a key.

## Try it in a minute

1. Find REV-032 and include it in a brief. Search for processing and filter to PhonePe.
2. Check whether another record actually supports the same claim. Keyword matches alone do not establish duplication.
3. Choose Investigate. Propose checking payment status before a retry. Track duplicate successful transfers per pending transfer and monitor legitimate retry completion. Export Markdown to see the evidence IDs.

## What was tested

On the original 450-review snapshot, hybrid search returned 18 of 18 target IDs in the first five results. Word search found 17. The difference was REV-053. Six unrelated probes and six instruction screening cases passed. These hand-written examples are regression tests. They do not measure churn prevention or generated brief accuracy.

## Run locally

Open web/index.html for the public edition. The public index includes ratings, dates and dictionary matches. Only 18 accounts have individual paraphrases. Original review text stays out of this repository.

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python data/fetch_real_reviews.py
python -m streamlit run app.py
~~~

The fetcher requests a fresh sample from Indian app stores. Results and review IDs change. The historical probes in evals/offline.py require the original snapshot. Re-label the queries before running on a new sample. The live generation benchmark has no published results.
