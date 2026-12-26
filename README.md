# SleepReplay

Can an AI learn new categories without losing old ones? Follow one cat through five lessons, inspect a 100-example memory, and compare what two replay strategies recover. SleepReplay uses recorded CIFAR-10 predictions from 20 CPU training runs.

[Live exhibit](https://sleepreplay.vercel.app/) · [Try the experiment](https://sleepreplay.vercel.app/#demo) · [See a missed recovery](https://sleepreplay.vercel.app/failure) · [Download the offline exhibit](https://github.com/NONion15/SleepReplay/raw/refs/heads/main/SleepReplay-offline.zip)

![SleepReplay opening](intro-1440.png)

For offline use, extract the archive and open [SleepReplay.html](SleepReplay.html). Keep [replay-failure.html](replay-failure.html) alongside it. No server or GPU is required.

Read the [training and evaluation record](METHODS.md) and [design decisions](DESIGN.md).

## Research journey

Scroll past the opening or choose **Our research**. The four chapters explain replay during rest, the five category pairs, the 100-slot constraint and the final trade-off. The memory switch compares actual final buffers from seed 11, grouped by label. The final chart averages all five seeds. Choose **Demo** to start the guided experiment.

## Walkthrough

[Watch the 60-second walkthrough](https://sleepreplay.vercel.app/SleepReplay-demo.mp4)

Choose **Start experiment** or append `#demo` to the exhibit URL to open the guided view. The dotted cat on the landing page is a decorative illustration. The experiment uses the actual CIFAR-10 photo. Use the SleepReplay wordmark to return home.


Start with test photo #8 and seed 11. Teach vehicles, make a guess or skip, and choose a practice strategy. Compare both to see how recovering animal accuracy affected vehicle accuracy. Continue to all five runs and reveal the storage comparison. The two strategies use separate recorded training histories. Photo #8 was selected after observing predictions. The dedicated counterexample page compares a missed recovery (#77), a recovery (#8) and an initial error (#0).

Choose **Explore data** to browse 24 test photos, five lessons, five seeds, four strategies and available replay buffers. The memory grid illustrates the pool available for practice. The logs do not include the exact sampling order. Resume with Escape. In **Present**, use left/right arrows to step, 1 or 2 for vehicles or mixed practice at the choice or result, E for exploration, R to reset and P to exit. Use Tab and Enter for other controls.

[Desktop opening](intro-1440.png) · [Phone opening](intro-390.png) · [Comparison](compare-1440.png) · [Five-run evidence](evidence-390.png)

## Reproduce

Run from this directory with uv, curl and CPU PyTorch on Linux. The first preparation downloads the [binary archive](https://www.cs.toronto.edu/~kriz/cifar.html) and pretrained weights. Files are checked before use. Regeneration overwrites the local outputs.

```sh
uv venv --python 3.12 .venv
uv pip install --torch-backend cpu -r requirements.txt
.venv/bin/python prepare.py
.venv/bin/python experiment.py
.venv/bin/python audit.py pilot.json
.venv/bin/python experiment.py --final
.venv/bin/python audit.py results.json
.venv/bin/python report.py
```

See [protocol](METHODS.md) for split, controls and fixed order. The seed-0 validation run reproduced every prediction and buffer ID on repetition. The audit checks feature split membership, class eligibility, counts, predictions and updates. [Final logs](results.json) include all evaluation IDs in prediction order. [Report generation](report.py) builds the figure and offline HTML. Video and screenshot are separate captures.

## Final test results

Means and sample standard deviations over five seeds, in percent. Forgetting is in percentage points.

| Training | Earlier eight | Latest two | All ten | Forgetting |
|---|---:|---:|---:|---:|
| Stop | 0.00 ± 0.00 | 97.68 ± 0.06 | 19.54 ± 0.01 | 85.64 |
| Extra current | 0.00 ± 0.00 | 97.76 ± 0.04 | 19.55 ± 0.01 | 86.66 |
| Reservoir | 59.38 ± 3.79 | 60.24 ± 13.50 | 59.55 ± 1.73 | 14.19 |
| Balanced | 61.48 ± 1.40 | 65.80 ± 3.01 | 62.34 ± 1.10 | 13.76 |

Balanced minus reservoir on earlier categories for seeds 11, 22, 33, 44 and 55 was +1.425, −0.0875, +4.45, −1.625 and +6.3125 points. Mean +2.095 points. Before the last extra phase every arm had 0% earlier accuracy. Strong bias toward the newest labels can produce such a score even if useful older features remain.

The stop condition used 500 updates (32,000 presentations). Each other condition used 700 updates (44,800 presentations). Total timed classifier training and evaluation for 20 runs took about 2.84 seconds on the local CPU, excluding downloads, feature extraction, loading and file export. The model can only revisit stored examples during replay. The full offline cache is larger than those 100 slots.

## Credits

CIFAR-10 by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton. MobileNetV3 Small weights from torchvision. Sora is included under its [font license](Sora-OFL.txt). [Triangle](https://github.com/dagmawibabi/triangle) informed the visual direction.

The entrant selected the project, set the CPU constraint, requested the photo experiment and directed the design iterations. OpenAI Codex and research agents assisted with ideation, literature research and experimental design. Codex implemented and ran the experiment, built the interface, verified results, and prepared documentation and presentation materials.

## Hosted version

Open [Results](https://sleepreplay.vercel.app/#findings) and choose a run to compare the same training run across strategies. The mean gives each of the five seeds equal weight. The one-minute walkthrough is available below the opening section.

Run `python3 build_web.py` from the repository root to generate the hosted site in an empty or previously generated `dist/` directory. Copy `vercel.json` into that directory and deploy only its contents with Vercel. The hosted build keeps test photos inline and loads training thumbnails as needed. The portable HTML embeds both sets. Keep the MP4 next to the offline HTML for video playback.
