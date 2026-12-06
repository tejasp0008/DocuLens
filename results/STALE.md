# Stale result files — do not quote these numbers

Files whose names carry `__STALE_drifted_refs` were computed against a corpus
that was internally inconsistent, and the numbers in them are not numbers about
this pipeline.

## What was wrong

Until the generator clock was pinned (`fix: pin generator reference_date to
2026-11-10`), the generator resolved Faker's relative dates against
`date.today()`. By 2026-12-05 the two halves of the corpus had been produced on
different days:

- `data/degraded/*.png` — rendered 2026-11-10, the authentic v1-era images
- `data/clean/*.txt` — regenerated 2026-12-02, carrying that day's dates

Every degraded image was therefore scored against a ground truth that described
a *different document*. The effect is a per-document constant CER offset of
0.0061 to 0.0093, identical across methods — small enough to look like a result
and large enough to matter.

## The files

| file | what it is | why it is stale |
| --- | --- | --- |
| `ocr_long__subset_6docs__STALE_drifted_refs.csv` | 6 of 18 test documents × 16 conditions × 4 methods, 384 calls | scored against drifted references |
| `ocr_summary__subset_6docs__STALE_drifted_refs.csv` | per-method summary of the above | same |
| `../outputs/ocr_eval_stale_pre_fix/ocr_compare__247calls_drifted_refs.csv` | checkpoint of 247 completed calls from the interrupted full run | same; moved out of the resume path so a restart cannot adopt it |
| `../outputs/ocr_eval_stale_pre_fix/full_run__drifted_refs.log` | that run's log | same |

They are kept, not deleted, because they are the evidence of what the defect
did and the record of how it was found. The engine *ordering* in them survives
the offset, since every method saw the same images and the same reference — but
no absolute figure in them should be quoted.

## What replaces them

The rerun on the pinned corpus writes `results/ocr_long.csv`,
`results/ocr_summary.csv` and `results/ocr_confidence.csv` with no suffix. See
the dataset-version table in `README.md` for which dataset every result file
belongs to.

---

## Pending: the CNN classifier artefact

`outputs/models/classifier_cnn.pt` was **trained on the superseded Dec-2
corpus**. It has been *evaluated* on the pinned 2026-11-10 corpus, and the
numbers barely moved — test accuracy 0.8571 to 0.8589, a single page out of
560, with 13 of 16 capture conditions identical — so there is no metric reason
to retrain.

There is a provenance reason. `README.md` states which dataset every result
file belongs to, and the `cnn_resnet18` rows of `results/classifier_long.csv`
come from a model fitted to data that no longer exists. That is the same class
of claim this whole correction was about: a number is only attributable if the
thing that produced it is. The `baseline_layout` rows are clean — that model
was refitted on the pinned corpus, and its numbers are identical to four
decimal places (0.7286 present, 0.6893 masked), because its 33 features are
row- and column-ink profiles that barely depend on which names and dates are
printed.

Retraining the CNN is a 12-epoch CPU/MPS job. It is not done here, and the
`cnn_resnet18` rows should carry that caveat until it is.
