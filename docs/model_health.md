# What a model's health verdict means

Every model has one verdict. The client report, the dashboard, the grades
and the MCP tools read it from the same place
([`health_rules.judged`](../src/rapid_mmm/health_rules.py)), and it is the
worst of three things: the model's own figures, every check in its export,
and the overall status its engine gave it. The grades take "Not reliable" and
"Unknown" from it. Their own convergence part looks at the sampler figures
alone.

| Verdict | Status | When | What happens to its numbers |
| --- | --- | --- | --- |
| **Healthy** | PASS | Every figure and check below passes | Shown |
| **Usable with caution** | REVIEW | At least one needs review or is not assessed, and none fails | Shown; the dashboard's model health tab and `get_model_health` give the reason |
| **Not reliable** | FAIL | At least one fails | Left out of the report and the dashboard, which say which check failed |
| **Unknown** | UNKNOWN | The export has no figures, no checks and no status | Left out of the report and the grades; the dashboard shows them, marked Unknown |

## Not assessed

A check that should be there and can't be done is **not assessed**. It is
held at REVIEW, so a model can't be Healthy with one. This covers a missing
figure (R-hat, divergences, number of draws, effective sample size, R² or
MAPE), an export with no overall status, an export with no list of checks,
and a Robyn model that doesn't say whether its search converged. A status
this version doesn't recognise is read as REVIEW too.

## The figures and their thresholds

| Figure | Pass | Review | Fail | Engines |
| --- | --- | --- | --- | --- |
| Max R-hat | ≤ 1.01 | ≤ 1.05 | above 1.05, or undefined | hb, PyMC-Marketing, Meridian |
| Divergent draws | none | ≤ 1% of draws | above 1% | hb, PyMC-Marketing, Meridian |
| Minimum bulk effective sample size | ≥ 400 | ≥ 100 | below 100, or undefined | hb, PyMC-Marketing, Meridian |
| R² | 0 or above | | below 0 | all four |
| MAPE | ≤ 20% | above 20% | | all four |

R² and MAPE are taken on the held-out weeks when there are any, and on the
weeks the model was fitted on when there are none. An R² below 0 means the
model predicts those weeks worse than their average does. A holdout of one
week has no R², so its goodness of fit is not assessed. Region-weeks masked
out of a Meridian fit aren't a holdout: that model is judged on the weeks it
was fitted on.

Robyn doesn't sample, so the first three rows don't apply to it.

## The checks

| Check | Result | Engines |
| --- | --- | --- |
| Any other check in the export at REVIEW or FAIL | the same | all four |
| The engine's overall status, when it is worse than its checks | the same, shown as "Engine review" | all four |
| Robyn's search did not converge | REVIEW | Robyn |
| DECOMP.RSSD above 0.3 | REVIEW | Robyn |
| Fewer than 5 models in the selected cluster | REVIEW | Robyn |
| A lift test missed by more than 30% (MAPE.LIFT) | REVIEW | Robyn |
| A holdout Robyn's search has seen | REVIEW | Robyn |
| A region in the data is missing from the model | FAIL | hb, PyMC-Marketing, Meridian |
| The model was fitted on data with region-weeks or weeks missing | REVIEW | every export that records its weeks |
| The model was fitted with [`--skip-check`](commands.md#the-check-before-every-fit), past a problem in its data | REVIEW, with the reason given | all four |

Meridian also runs its own review (baseline, posterior predictive check and
others). Its results count as they are, except convergence, which follows
the table above.

## What the verdict doesn't cover

- **The data itself.** When the [data check](data_requirements.md) blocks a
  file, the report stops with the reason and every grade is held at D. The
  verdict of a model already fitted on that file doesn't change.
- **Regional fit.** R² and MAPE are judged on the national figures
  whenever the export has them.
- **A holdout that isn't clean.** Where an engine has used the held-out
  weeks, the dashboard's model health tab says so. Only Robyn's search lowers the verdict.
- **The no-media forecast.** When a models folder has a no-media benchmark
  and the model doesn't beat it, the MCP tools and a dashboard built from
  that folder lower Healthy to Usable with caution. So do the report and a
  dashboard built from a run file, which read the forecast
  [the run file names](commands.md#report), or one listed in the
  `models.json` beside it. The report's model health slide gives each
  model's result, or says that none was compared. The grades don't read
  this forecast.
- **Whether the answer is right.** A Healthy model sampled well and fits.
  How far to trust a channel's return is what the
  [evidence grades](evidence.md) are for.

Why the thresholds are what they are is in
[validation](validation.md#convergence-one-standard-for-every-engine).
Reports and dashboards link to this page as it was in the version that built
them, so an older one keeps the thresholds it used.
