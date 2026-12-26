"""Build the public Vercel directory from the portable exhibit, without training data."""
import base64
import json
import shutil
from pathlib import Path

out = Path('dist')
(out / 'photos').mkdir(parents=True, exist_ok=True)
origin = 'https://sleepreplay.vercel.app'
repo = 'https://github.com/NONion15/SleepReplay'
for name in ['SleepReplay-demo.mp4', 'results.json', 'intro-1440.png']:
    shutil.copyfile(name, out / name)

def publish(source, filename, route, title, description):
    meta = f"""
<link rel="canonical" href="{origin}{route}">
<link rel="icon" href="/icon.svg" type="image/svg+xml">
<meta name="theme-color" content="#07070f">
<meta name="description" content="{description}">
<meta property="og:site_name" content="SleepReplay">
<meta property="og:type" content="website">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{description}">
<meta property="og:url" content="{origin}{route}">
<meta property="og:image" content="{origin}/intro-1440.png">
<meta property="og:image:alt" content="A cat made of violet particles beside the question Can AI learn without forgetting?">
<meta name="twitter:card" content="summary_large_image">"""
    source = source.replace('</title>', '</title>' + meta)
    source = source.replace('href="README.md"', f'href="{repo}"')
    source = source.replace('href="METHODS.md"', f'href="{repo}/blob/main/METHODS.md"')
    source = source.replace('SleepReplay.html', '/').replace('replay-failure.html', '/failure')
    (out / filename).write_text(source)

page = Path('SleepReplay.html').read_text()
prefix, payload = page.split('const data=', 1)
data, offset = json.JSONDecoder().raw_decode(payload)
for key, photo in data['photos'].items():
    if int(key) < 50000:
        (out / 'photos' / f'{key}.png').write_bytes(base64.b64decode(photo[1]))
        photo[1] = None
page = prefix + 'const data=' + json.dumps(data, separators=(',', ':')) + payload[offset:]
logo = page.split('class="brand"><svg', 1)[1].split('</svg>', 1)[0]
(out / 'icon.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg"' + logo.replace('#493ce2','#9689ff') + '</svg>')
publish(page, 'index.html', '/', 'SleepReplay · Can AI learn without forgetting?',
        'An AI calls a cat a car. Explore what 100 stored examples brought back and what replay cost across five runs.')
publish(Path('replay-failure.html').read_text(), 'failure.html', '/failure',
        'Where replay fell short · SleepReplay', 'Follow three test photos through the same lesson and see which mistakes survived replay.')
