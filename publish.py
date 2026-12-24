"""Create the public search index without redistributing reviewer text."""
import csv,json,re
from pathlib import Path
base=Path(__file__).parent
topics={
"Refunds":"refund refunds refunded reimbursement cashback",
"Payments":"payment payments pay paid transaction transactions debited deducted upi money bank transfer balance processing",
"Delivery":"delivery delivered delay delayed late rider driver partner address minutes location time",
"Order changes":"cancel cancelled canceled cancellation missing wrong exchange return damaged expired quality",
"Support":"help support customer care chat agent bot response complaint resolution",
"Pricing":"price pricing expensive fee fees charges charge cost discount coupon offer free",
"Account":"login account password otp verification blocked sign register",
"Subscriptions":"subscription trial premium pro limit daily ads ad split expenses expense",
"Performance":"crash crashes slow loading update bug bugs error working stuck",
"Experience":"good great excellent best nice easy fast useful bad poor worst horrible service experience"
}
def build():
    rows=[]
    with (base/'data/reviews_corpus.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            words=set(re.findall('[a-z]+',r['review_text'].lower()))
            tags={t:sorted(words.intersection(v.split())) for t,v in topics.items() if words.intersection(v.split())}
            rows.append([r['review_id'],r['app_name'],int(r['rating']),r['platform'],r['date'],tags])
    assert len(set(r[0] for r in rows))==len(rows)
    (base/'data/public-index.json').write_text(json.dumps(rows,separators=(',',':')),encoding='utf8')
if __name__=='__main__':build()
