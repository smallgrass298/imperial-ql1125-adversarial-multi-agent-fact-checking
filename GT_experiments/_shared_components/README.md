# Shared Components

This directory is the common implementation library for the game-theoretic
experiments. It contains functions that are required by more than one RQ1--RQ3
experiment, such as data cleaning, metric calculation, prompt protocols,
candidate construction, contextual value prediction and payoff-based
selection.

The folders below are **not additional experiments** and their names do not
introduce extra dissertation experiment IDs. A paper-facing experiment remains
identified by its location under `RQ1`, `RQ2` or `RQ3`. Those experiments import
the shared modules so that the same definition of a metric, action or protocol
is used consistently across comparisons. Removing these modules would break
the imports used by the retained RQ experiments; changing them could also
change more than one experiment at once.

During reproduction, `tools/create_runtime_view.sh` maps these readable
functional directories to the internal Python package names expected by the
archived experiment code. This changes only the temporary import layout; it
does not modify prompts, model outputs, policies, metrics or reported results.

## `data_and_metrics`

- `core_metrics_and_protocols`: shared label/evidence metrics and basic parsing.
- `clean_data_and_runtime`: deterministic split cleaning, evidence-chain
  handling and runtime utilities.

## `protocols_and_prompts`

Prompt and response protocols for independent debate, grounded disagreement,
conditional and typed Adversaries, protocol repair, derived responses and the
selective follower.

## `candidate_generation`

Construction and ranking of evidence actions, including semantic features used
to compare ADD, REMOVE and ACCEPT candidates.

## `contextual_models`

Context-dependent value modelling and public features describing Proposer
strategies and reports.

## `payoff_and_selection`

Post-selection utilities, pairwise choice rules and semantic evaluation helpers
used to compare candidate actions and calculate realised outcomes.

The functional grouping changes only the repository layout. The helper in
`tools/` creates a temporary import-compatible runtime view, so the archived
experiment code runs without rewriting its internal package imports.
