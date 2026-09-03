# Repository Tools

These scripts support reproducibility; they do not implement an experiment or
change any result.

## `create_runtime_view.sh`

Creates a temporary directory containing the package layout expected by the
archived Python imports. The readable RQ/E and functional directory structure
in the repository is left unchanged. The mapping is stored in the hidden
`.runtime_packages.tsv` file.

Manual use:

```bash
bash tools/create_runtime_view.sh /tmp/gt-runtime
```

## `check_experiment.sh`

Creates a temporary runtime view, runs the unit tests associated with one
paper-facing experiment ID, and removes the temporary directory afterwards.

```bash
bash tools/check_experiment.sh RQ3-E2
```

The tools do not submit PBS jobs, download models or run claim generation.
PolitiHop data files and model weights must be supplied separately.
