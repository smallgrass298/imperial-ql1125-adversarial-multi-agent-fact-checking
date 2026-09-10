# Code Structure

## Reader-facing experiment code

The code presented as dissertation evidence is stored under
`Baseline_experiments`, `Topology_experiments`, `Dataset_analysis`, and
`GT_experiments/RQ1`--`RQ3`. Directory names match the identifiers and
descriptive names used in the thesis.

Some RQ experiments contain more than one component:

- RQ2-E1 contains the initial mechanism and the later factorial game.
- RQ2-E4 contains the base bond mechanism, score gate and typed-action form.
- RQ3-E1 contains the mechanism and its paired 200-claim evaluation.
- RQ3-E2 contains the final dynamic PAJ mechanism and its statistical audit.
- RQ3-E3 reuses the two-stage selector as the final selective-deployment study.
- RQ3-E4 contains the FEVER data preparation, contextual selector and held-out evaluation.

## Shared components

`GT_experiments/_shared_components` contains implementation modules imported by
the reader-facing experiments. They are grouped into five functional areas:

- `data_and_metrics`;
- `protocols_and_prompts`;
- `candidate_generation`;
- `contextual_models`;
- `payoff_and_selection`.

These components are not counted as additional experiments in the dissertation.

## Runtime compatibility

The original execution code used package-level imports between experiments.
`tools/create_runtime_view.sh` copies the clean RQ-organised sources into a
temporary runnable layout. The mapping is kept in the hidden tool manifest
`tools/.runtime_packages.tsv`; it exists only for execution compatibility and
does not define the paper-facing version names.

## Execution files

The source release keeps the Python implementations and unit tests. The many
PBS files used to request CX3 resources were site-specific scheduler wrappers,
not separate algorithms, and are therefore omitted. Generated rollouts and
logs are also omitted; compact reported summaries are stored in `results/`.

## Excluded material

- exploratory experiments not cited by the dissertation;
- archived unsuccessful versions not imported by a retained experiment;
- virtual environments, model weights and model caches;
- PBS scripts and logs, bytecode, submission receipts and temporary files;
- unreported rollout/artifact directories;
- raw chat transcripts, meeting documents and dissertation build files.
