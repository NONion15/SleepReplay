"""Package recorded results and real thumbnails in a portable, offline demo."""
import base64
import io
import json
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

data = np.load('features.npz')
rows = {int(i): j for j,i in enumerate(data['ids'])}
photos = data['images']
doc = json.loads(Path('results.json').read_text())
probes = [int(i) for i in data['ids'][10000:] if data['y'][rows[i]] < 2][:24]
used = set(probes)
groups = {}
# Use the full prediction logs before limiting the interactive gallery to 24 photos.
events = next(r['events'] for r in doc['runs'] if r['seed']==11 and r['arm']=='balanced')
history = [dict(zip(e['evaluation'], e[phase]['predictions']))
           for e, phase in [(events[0], 'after'), (events[1], 'before'), (events[1], 'after')]]
truth = dict(zip(data['ids'], data['y']))
correct = [i for i, prediction in history[0].items() if truth[i] == prediction]
case = dict(initial=len(correct), missed=sum(int(history[1][i] != truth[i] and
            history[2][i] != truth[i]) for i in correct), photos=[])
for i, expected in [(50077, [0,2,1]), (50008, [0,2,0]), (50000, [1,2,1])]:
    answers = [phase[i] for phase in history]
    if truth[i] != 0 or answers != expected:
        raise ValueError('Review the selected examples and copy before publishing')
    case['photos'].append(dict(id=i-50000, answers=[['Cat','Dog','Car','Truck'][v] for v in answers]))

for run in doc['runs']:
    for event in run['events']:
        used.update(event['buffer'])
        indices = {i:j for j,i in enumerate(event.pop('evaluation'))}
        for phase in ('before','after'):
            scores = event[phase]
            scores['predictions'] = [scores['predictions'][indices[i]] for i in probes]
    last = run['events'][-1]['after']['scores']
    groups.setdefault(run['arm'], []).append([np.mean(last[:8]),np.mean(last[8:]),np.mean(last)])


def photo(i):
    raw = io.BytesIO()
    Image.fromarray(photos[rows[i]].transpose(1,2,0)).save(raw,format='PNG')
    return [int(data['y'][rows[i]]), base64.b64encode(raw.getvalue()).decode()]


doc.update(probes=probes, photos={i:photo(i) for i in sorted(used)}, groups=groups)
font = base64.b64encode(Path('sora-latin.woff2').read_bytes()).decode()
license_text = Path('Sora-OFL.txt').read_text()
page = Path('template.html').read_text().replace('EMBED_SORA', font)
page = page.replace('/*DATA*/', json.dumps(doc))
Path('SleepReplay.html').write_text(page + '\n<!-- ' + license_text + ' -->')
for item in case['photos']:
    item['image'] = doc['photos'][item['id']+50000][1]
failure = Path('failure-template.html').read_text().replace('EMBED_SORA', font)
failure = failure.replace('/*CASE_DATA*/', json.dumps(case))
Path('replay-failure.html').write_text(failure + '\n<!-- ' + license_text + ' -->')
fig, ax = plt.subplots(figsize=(9,4.8), layout='constrained')
for i,(name,color) in enumerate(zip(['Earlier eight categories','Latest two categories'],['#4733a9','#00816f'])):
    vals = np.array(list(groups.values()))[:,:,i]*100
    xx = np.arange(4) + (i-.5)*.39
    bars = ax.bar(xx,vals.mean(1),width=.37,color=color,label=name,alpha=.85)
    ax.bar_label(bars,fmt='%.1f%%',padding=4)
    ax.scatter((xx[:,None]+np.linspace(-.12,.12,5)).flatten(),vals.flatten(),s=15,
               color=color,edgecolor='white',linewidth=.6,zorder=3)
ax.set_xticks(range(4), ['Stop','Extra current only','Random reservoir','Balanced replay'])
ax.set_ylim(-2,112)
ax.set_ylabel('Final test accuracy (%)')
ax.spines[['top','right','bottom']].set_visible(False)
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.10),ncol=2,frameon=False)
fig.suptitle('SleepReplay   /   CIFAR-10 after five lessons',fontsize=16)
ax.set_title('Bars show means. Each dot is one of five paired seeds. Frozen MobileNetV3 features.',fontsize=10)
fig.savefig('comparison.png',dpi=190)

with ZipFile('SleepReplay-offline.zip', 'w', ZIP_DEFLATED) as package:
    for name in ['SleepReplay.html', 'replay-failure.html', 'README.md', 'METHODS.md',
                 'DESIGN.md', 'SleepReplay-demo.mp4', 'Sora-OFL.txt', 'experiment.py', 'audit.py', 'prepare.py',
                 'report.py', 'requirements.txt', 'results.json', 'sora-latin.woff2',
                 'template.html', 'failure-template.html', 'comparison.png',
                 'intro-1440.png', 'intro-390.png', 'compare-1440.png', 'evidence-390.png']:
        if Path(name).exists() or not name.endswith('.png'):
            package.write(name)
