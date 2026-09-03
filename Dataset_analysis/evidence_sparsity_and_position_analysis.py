import pandas as pd
import ast
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / 'data'
df = pd.read_csv(DATA_DIR / 'politihop_train.tsv', sep='\t')

noise_ratios = []
evidence_positions = []

for idx, row in df.iterrows():
    try:

        ruling_sentences = ast.literal_eval(str(row['ruling']))
        total_sentences = len(ruling_sentences)


        evidence_dict = ast.literal_eval(str(row['annotated_evidence']))
        golden_indices = []
        for v in evidence_dict.values():
            golden_indices.extend(v)


        golden_indices = list(set([int(i) for i in golden_indices]))
        num_golden = len(golden_indices)

        if total_sentences > 0:

            ratio = num_golden / total_sentences
            noise_ratios.append(ratio)


            for gi in golden_indices:
                if gi < total_sentences:
                    position = gi / total_sentences
                    evidence_positions.append(position)
    except:
        continue

# ==========================================

# ==========================================
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))


sns.histplot(noise_ratios, bins=30, kde=True, color="teal", ax=axes[0])
axes[0].set_title('1. Signal-to-Noise Ratio in Evidence Pool', fontweight='bold', pad=15)
axes[0].set_xlabel('Percentage of "Golden Evidence" in Full Article')
axes[0].set_ylabel('Frequency')

median_ratio = np.median(noise_ratios)
axes[0].axvline(median_ratio, color='red', linestyle='dashed', linewidth=2)
axes[0].text(median_ratio + 0.02, axes[0].get_ylim()[1] * 0.9, f'Median: {median_ratio:.1%}', color='red',
             fontweight='bold')


sns.histplot(evidence_positions, bins=20, kde=True, color="coral", ax=axes[1])
axes[1].set_title('2. Location of Golden Evidence in Text (Lost in the Middle?)', fontweight='bold', pad=15)
axes[1].set_xlabel('Relative Position in Article (0 = Beginning, 1 = End)')
axes[1].set_ylabel('Frequency of Golden Evidence')

plt.tight_layout(pad=3.0)
plt.show()

print("Evidence sparsity and relative-position analysis complete.")
