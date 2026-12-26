# Designing SleepReplay

## The brief

A judge has about a minute to understand why learning a new category can disrupt an old one. The design succeeds when a visitor can point to the same image at three moments, explain how the answer changed and name a cost of recovering earlier performance.

## Decisions and evidence

| Constraint or observation | Decision | How to check it |
|---|---|---|
| CIFAR-10 inputs are 32 pixels square. Enlarging the opening photo made the page look out of focus. | Use an original particle portrait to introduce the question. Reserve the real photograph for the experiment and identify it by test ID. | Enter the demo. The illustration must never appear as an input or prediction. |
| Readers wanted to understand the research before trying the experiment. Presenters wanted a short path. | Give the opening two paths. The research chapters lead from reactivation to lessons, storage and evidence. The demo has its own address. | Follow both paths on a phone and return without hunting for navigation. |
| The Triangle reference used a strong headline, space and a responsive field. Its motif competed with our portrait when both occupied the same area. | Separate foreground from background. Carve a quiet region around the cat. Place motion on the object the visitor touches. | Inspect the silhouette, text and primary action with motion turned off. |
| Brushing the portrait suggests fragility. | Project particles with depth, let them scatter locally, then settle. Blinking and mint eyes make the subject recognizable. This interaction is decorative and conveys no experimental result. | Use touch, keyboard and reduced motion. Check that the experiment remains accessible even without the effect. |
| Visitors could confuse a successful photograph with the overall outcome. | Keep the image stable, change its answer, then show group accuracy and the newest-class cost. Show different test groups separately. | Compare photo 8 with photo 77 in the same run. The group result must be identical. |
| A first-time visitor following the failure link landed in a drawer with multiple settings. | Give the question a dedicated page. Start with the missed recovery, then offer two further examples under the same conditions. | Read the page without operating a control. The first and last answers should explain the headline. |

## The process worth reusing

1. Ask what someone should be able to do or explain after one visit. Write one concrete test of that outcome.
2. Inspect the real material at its actual resolution and scale. Identify what must remain literal and where interpretation helps.
3. Sketch two genuinely different ways to organize the task. For SleepReplay the useful comparison was between an open laboratory and a short guided story. Keep the laboratory available for challenges.
4. Borrow the useful behavior from a reference. Test whether its styling still fits the new content. A clinical table, reading app or checkout would need very different choices.
5. Build one complete path with real content. Include the case that weakens the pitch. Remove details that repeat information or compete with the main action.
6. Inspect the rendered work at several sizes. Record what changed, why, and how it was verified. A browser pass proves behavior on those devices. Understanding still needs a first-time visitor test.

The project uses Sora under the included [font license](Sora-OFL.txt). The interaction reference was [Triangle](https://github.com/dagmawibabi/triangle). The portrait is drawn in the exhibit code.
