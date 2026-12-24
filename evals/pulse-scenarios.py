"""Deterministic synthetic retrieval scenarios. No store or model access."""
import csv,io,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from api.pulse import analyze
cases=[
 ('playback','videos freeze','Videos freeze when I switch to full screen.','I love the new videos.'),
 ('banking','refund missing','My refund is missing after ten days.','The refund arrived today, thanks.'),
 ('maps','wrong directions','The app shows wrong directions to the station.','Voice directions are too quiet.'),
 ('reading','bookmarks disappear','My bookmarks disappear after I reopen a book.','Adding bookmarks is easy.'),
 ('fitness','GPS tracking stops','GPS tracking stops halfway through my run.','GPS tracking works perfectly.'),
 ('music','offline downloads fail','Offline downloads fail even with enough storage.','The new offline mode works.'),
 ('auth','OTP not received','OTP never arrived so I could not sign in.','OTP arrived and login was smooth.'),
 ('grocery','late delivery','Delivery was three hours late.','My grocery delivery arrived early.'),
 ('paraphrase','video playback glitches','The picture keeps stuttering when a clip plays.','Excellent app for entertainment.'),
 ('missing','cancel subscription',None,'I signed up for a new subscription today.'),
 ('missing','battery drain',None,'The app uses too much mobile data.'),
 ('auth','verification code not received','I did not get my one-time code.','My verification code arrived immediately.'),
 ('media','clips stutter','Reels stuttered after the update.','I love watching video clips.'),
 ('missing','OTP not received',None,'Received the OTP instantly, no delays.'),
 ('missing','video glitches',None,'Everything plays smoothly in full screen.'),
 ('missing','app crashes',None,'The app looks beautiful.')]
result=[]
for i,(domain,q,yes,no) in enumerate(cases):
    rows=[(5,'The interface looks good.'),(4,no),(1,'Customer support never replies.')]
    if yes:rows.insert(i%4,(2,yes))
    data=io.StringIO()
    csv.writer(data).writerows([('rating','review_text'),*rows])
    a=analyze(dict(text=data.getvalue(),query=q))
    hits=[x['review_text'] for x in a['hits']]
    result.append(dict(domain=domain,query=q,expected=yes,returned=hits,top_correct=(hits[0] if hits else None)==yes,
                       exact_set=set(hits)==({yes} if yes else set())))
out=Path(__file__).with_name('pulse-scenarios.json')
out.write_text(json.dumps(dict(label='Synthetic, developer-authored contrast tests. No real user data.',cases=result),indent=2),encoding='utf8')
print('Top match or abstention',sum(x['top_correct'] for x in result),'of',len(result))
print('Only expected evidence',sum(x['exact_set'] for x in result),'of',len(result))
for x in result:
    if not x['exact_set']:print(x['query'],x['returned'])
