"""Recompute scores from source IDs and predictions, independently of training."""
import json
import sys
import numpy as np

data = np.load('features.npz')
lookup = dict(zip(data['ids'], data['y']))
doc = json.load(open(sys.argv[1]))
test = doc['split']=='test'
evaluation = data['ids'][10000:] if test else data['ids'][8000:10000]
stats = {}
for run in doc['runs']:
    arm = run['arm']
    replay = arm in ['reservoir','balanced']
    assert len(run['events']) == 5
    matrix = []
    previous = set()
    for t,e in enumerate(run['events'],1):
        n = t*2
        assert e['evaluation']==[int(i) for i in evaluation if lookup[i]<n]
        truth = np.array([lookup[i] for i in e['evaluation']])
        buf = set(e['buffer'])
        assert len(buf)==len(e['buffer'])==(100 if replay else 0)
        assert buf <= set(data['ids'][:8000])
        assert all(i in previous or n-2 <= lookup[i] < n for i in buf)
        if arm=='balanced':
            assert np.ptp(np.bincount([lookup[i] for i in buf], minlength=n))<=1
        previous=buf
        for phase in ['before','after']:
            result=e[phase]
            assert result['updates']==100*t+(0 if arm=='sequential' else 40*(t-(phase=='before')))
            pred=np.array(result['predictions'])
            assert pred.shape==truth.shape and 0<=pred.min()<=pred.max()<n
            correct=pred==truth
            assert correct.mean()==result['accuracy']
            assert [correct[truth==c].mean() for c in range(n)]==result['scores']
        matrix.append(np.r_[np.array(e['after']['scores']).reshape(-1,2).mean(1),np.full(5-t,np.nan)])
    matrix=np.array(matrix)
    old=matrix[-1,:4].mean()
    forgetting=(np.nanmax(matrix[:-1,:4],axis=0)-matrix[-1,:4]).mean()
    stats.setdefault(arm,[]).append([old,matrix[-1,4],matrix[-1].mean(),forgetting,
                                    np.mean(e['before']['scores'][:8])])
    assert run['seed']==([11,22,33,44,55] if test else [0])[len(stats[arm])-1]
print(doc['split'],'old, latest, overall, forgetting, old before last offline phase')
for arm, values in stats.items():
    assert len(values)==(5 if test else 1)
    a=np.array(values)*100
    print(arm,a.mean(0).round(2),'SD',a.std(0,ddof=1).round(2) if test else '-')
diff=(np.array(stats['balanced'])-np.array(stats['reservoir']))[:,0]*100
print('paired differences',diff.round(3),'mean',diff.mean(),'seconds',sum(r['seconds'] for r in doc['runs']))
