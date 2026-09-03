# Dataset Analysis

The filenames describe the analysis reported in Chapter 3:

- split size, class balance and input-length comparisons;
- label-conditioned claim/evidence characteristics;
- evidence depth and alternative annotation paths;
- evidence sparsity and relative position.

The scripts expect the PolitiHop TSV files under the repository `data/`
directory. The unrelated exploratory NER/POS/noise script is not included.
The directory also contains the multi-reference evidence evaluation used for
the evidence-dependent results in Chapters 4 and 5. Generated claim-level
outputs are not distributed; the evaluation script reads them from an optional
ignored `generated_outputs/` directory.
