# Documentation

New to the project? Start with [HANDOVER.md](HANDOVER.md): access, where everything lives, current state and open tasks.

## guide/ — detailed reference, one guide per topic
- [environment.md](guide/environment.md): clusters, storage, conda environments, variables, tests.
- [data.md](guide/data.md): every dataset, how it was built, and how to rebuild it.
- [models.md](guide/models.md): the architecture and every checkpoint.
- [training.md](guide/training.md): Stage 1, Stage 2 and joint training in full.
- [evaluation.md](guide/evaluation.md): every evaluation and how to read it.
- [demos.md](guide/demos.md): inference, the Gradio and duplex demos, the demo pages.
- [troubleshooting.md](guide/troubleshooting.md): known failures and fixes.

## plans/ — design and what to build next
- [IDEAL_SETUP.md](plans/IDEAL_SETUP.md): the current status, the target choices, and what to do next.
- [MULTITASK.md](plans/MULTITASK.md): the multi-task training plan and the benchmark proposal.
- [PARALINGUISTICS.md](plans/PARALINGUISTICS.md): hearing intonation, pitch, speed and emotion.

## results/ — evaluations
- [EVAL_RESULTS.md](results/EVAL_RESULTS.md): all evaluation results, with what each one measures.
- `Latxa-Omni_evals_2026-11-07.xlsx`: the evaluation workbook from 2026-11-07.

## logs/ — running log
- [MULTITASK_LOG.md](logs/MULTITASK_LOG.md): dated log of every job and decision.

## archive/ — superseded plans and finished reviews
- [TRAINING_PLAN.md](archive/TRAINING_PLAN.md): the original SNAC design and staged plan (2026-11-07).
- [QWEN_OMNI_PLAN.md](archive/QWEN_OMNI_PLAN.md): the alternative of teaching Basque to Qwen-Omni (not pursued).
- [INSTRUCTIONS_REVIEW.md](archive/INSTRUCTIONS_REVIEW.md): review of the Latxa-70B instruction paraphrases.
- [shorten_examples.md](archive/shorten_examples.md): `--shorten` answer rewrites from job 57285.
