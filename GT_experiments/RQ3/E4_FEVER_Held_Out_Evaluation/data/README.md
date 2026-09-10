# FEVER data

The FEVER claim files and June 2017 Wikipedia snapshot are not redistributed
in this repository. `source/download_fever.py` downloads the official files,
and `source/data_pipeline.py` constructs deterministic, disjoint train,
validation, and test samples.

When using the temporary runtime view created by
`tools/create_runtime_view.sh`, place or extract the Wikipedia snapshot under:

```text
FEVER_in_domain_framework/data/wiki-pages/
```

Generated JSONL samples and manifests are written beneath
`FEVER_in_domain_framework/data/` and remain untracked.
