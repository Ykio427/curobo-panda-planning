from transfer import *
m=model()
rows=[]
for speed in [.12,.15,.18,.20]:
    for avoid in (False,True):
        data,info=run(m,avoid,speed)
        rows.append(dict(speed=speed,avoid=avoid,**info))
(OUT/'speed_tests.json').write_text(json.dumps(rows,indent=2))
assert all(r['passed']==r['avoid'] for r in rows)
assert all(r['min_gap_mm']<0 for r in rows if not r['avoid'])
t=np.arange(2.1,2.501,.02)
assert choose(np.array([ball(x,.18)+[0,.5,0] for x in t]),A)==0
print('Passed paired checks and off-path control')
