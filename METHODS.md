# SleepReplay | Training and evaluation record

Technical report for the December 2026 exhibit. This is a controlled classroom demonstration. The results concern one classifier architecture and one lesson order.

## What did we test?

A classifier learns five pairs of objects in succession. We asked whether revisiting 100 stored examples helped it classify earlier objects and what that practice cost on the latest pair. Our primary storage comparison was the difference between equal quotas and random storage in final accuracy on the first eight categories.

The biological motivation is [reactivation during rest and sleep](https://pubmed.ncbi.nlm.nih.gov/34371078/). We implemented supervised rehearsal, a technique studied in [On Tiny Episodic Memories in Continual Learning](https://arxiv.org/abs/1902.10486). The [sleep-like replay study by Tadros et al.](https://www.nature.com/articles/s41467-022-34938-7) used an unsupervised plasticity mechanism. SleepReplay has no sleep stages, biological recordings or human participants. The exhibit's contribution is making the comparison inspectable.

## 1. Trace a photograph to its source

[Alex Krizhevsky, Vinod Nair and Geoffrey Hinton’s CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) supplies 32 × 32 RGB photographs. [prepare.py](prepare.py) reads the [binary archive](https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz), checks its published MD5 value and reads five training batches followed by the test batch. Each row contains one label byte followed by three color planes. All source indices are zero-based.

| Use | Per category | Total | Selection |
|---|---:|---:|---|
| Train | 800 | 8,000 | First 800 positions of each shuffled training class |
| Validate | 200 | 2,000 | Next 200 positions |
| Unused | 4,000 | 40,000 | Remaining training photos |
| Test | 1,000 | 10,000 | Entire official test batch in original order |

NumPy's default generator uses split seed 20261226. Classes are shuffled in the order below. All runs share the split. IDs below 50,000 are source training rows. Add 50,000 to a test photo's displayed ID to find it in the logs. For example, test #77 is row 50077. It never enters rehearsal.

| Lesson | Categories | Original labels | Classifier indices |
|---|---|---|---|
| 1 | Cat, dog | 3, 5 | 0, 1 |
| 2 | Automobile, truck | 1, 9 | 2, 3 |
| 3 | Bird, airplane | 2, 0 | 4, 5 |
| 4 | Deer, horse | 4, 7 | 6, 7 |
| 5 | Frog, ship | 6, 8 | 8, 9 |

## 2. Separate seeing from learning

We used [torchvision MobileNetV3 Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) with [ImageNet weights](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth). The complete expected SHA-256 is in prepare.py. We kept the encoder in evaluation mode with gradients disabled. Its prior visual knowledge makes CPU training practical and limits conclusions about learning a visual representation from scratch.

We scaled channels to 0–1, resized to 96 × 96 with bilinear interpolation and align_corners disabled, then standardized RGB channels using means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). The 96-pixel input is our compute choice. Enlarging a photo adds no source detail. We applied the convolutional features and global average pooling, flattened and normalized each vector to unit length. The original classification head was bypassed.

The local features.npz contains x (20,000 × 576 float32), y (remapped labels), ids and images. Cache rows 0–7999 train, 8000–9999 validate and 10000–19999 test. Precomputing test features uses the same fixed transformation. They are excluded from gradient updates and buffer selection.

## 3. Teach five lessons

[experiment.py](experiment.py) initializes a linear layer with 576 inputs, ten outputs and 5,770 trainable parameters including biases. It uses cross-entropy loss and SGD at learning rate 3.0 without momentum or weight decay. For each lesson it shuffles 1,600 new examples four times. Each pass has 25 batches of 64, giving 100 updates per lesson.

After lesson t only the first 2t logits compete, including every class seen so far. The model receives no per-photo task hint. We score all eligible held-out examples immediately after the lesson and again after the optional practice phase. The next lesson starts from the resulting weights.

| Condition | Extra practice per lesson | Total updates |
|---|---|---:|
| Sequential | None | 500 |
| Current | Current pair only | 700 |
| Reservoir | 100 examples selected across the stream | 700 |
| Balanced | 100 examples divided among seen classes | 700 |

Each active practice phase samples 40 batches of 64 uniformly with replacement. A slot can be revisited many times. The control with extra current examples distinguishes additional updates from access to earlier data. Later lessons start from different weights across conditions.

## 4. Choose what to store

Assign every training example an independent random priority once per seed. At a lesson boundary combine surviving IDs with the incoming pair once, irrespective of the four training passes. The reservoir retains the 100 smallest keys. This gives every seen example equal inclusion probability. Equal quotas apply the same ranking within each class, splitting 100 slots by integer division and giving remainder slots to earlier labels. After six classes the first four get 17 slots each and the last two get 16 each. This tie rule slightly favors earlier labels.

The code stores indices into a shared cache. The restriction is on accessible rehearsal examples. Materializing 100 feature vectors alone would take 230,400 bytes, excluding labels, model, bookkeeping, priority array, logs and cache. The 100-photo grid shows eligibility for sampling. It cannot reconstruct the exact batch order from the logs.

## 5. Audit the evidence

Follow the [reproduction commands](README.md#reproduce). Validation used seed 0. Final runs used 11, 22, 33, 44 and 55. Within each seed we matched initialization and lesson order and separated random streams for lesson shuffles, memory priorities and practice draws. Each run records both checkpoints as predictions and metrics. Model weights are regenerated by training.

[Audit code](audit.py) joins evaluation IDs to labels, checks buffer membership and update counts, and recomputes scores from [the raw log](results.json). A separate local rerun reproduced all 20 records exactly after excluding elapsed seconds. This verification started from the existing feature cache. Download and feature extraction were outside the repeat check.

For each seed average the first eight final class accuracies and separately the newest two. Report means and sample standard deviations across seeds. Earlier accuracy with equal quotas averaged 61.48% against 59.38% for the reservoir. The paired difference before rounding was +2.095 percentage points. Three differences were positive and two negative. Newest accuracy with equal quotas averaged 65.80% against 97.76% with additional current-only practice. See [complete results](README.md#final-test-results). The lesson order was fixed. Five seeds provide a descriptive comparison.

For forgetting, take each earlier pair’s highest end-of-lesson accuracy before the final lesson, subtract its final accuracy and average across the four pairs. The number of competing classes increases. A drop to zero can reflect bias toward recent labels and cannot establish complete erasure.

## 6. Explain an individual failure

[report.py](report.py) generates the exhibit and [failure page](replay-failure.html). In the balanced seed-11 run, join the first lesson's after predictions with the second lesson's before and after predictions using evaluation IDs. Compare each to the original label. Of 2,000 cats and dogs, 1,562 started correct. All 2,000 were wrong immediately after the vehicle lesson. Among the 1,562 initially correct, 131 remained wrong after practice, or 8.4%. The full animal group finished with 1,467 correct, including 36 that started wrong. These denominators answer different questions.

| Selected test photo | First lesson | After vehicles | After replay | Interpretation |
|---|---|---|---|---|
| 77 | Cat | Car | Dog | Previously correct, still wrong |
| 8 | Cat | Car | Cat | Recovered |
| 0 | Dog | Car | Dog | Initially wrong |

The three examples were selected after inspecting predictions. Use the counts for frequency. Neither this example nor the 8.4% conditional rate describes the entire five-seed experiment.
