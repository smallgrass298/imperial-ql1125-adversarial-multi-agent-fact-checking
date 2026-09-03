# Dataset Analysis

The filenames describe the analysis reported in Chapter 3:

- split size, class balance and input-length comparisons;
- label-conditioned claim/evidence characteristics;
- evidence depth and alternative annotation paths;
- evidence sparsity and relative position.
- re-scoring generated outputs against alternative gold evidence chains.

The scripts expect the PolitiHop TSV files under the repository `data/`
directory. The unrelated exploratory NER/POS/noise script is not included.
Generated claim-level outputs are not distributed; the multi-chain scoring
script reads them from an optional ignored `generated_outputs/` directory.
