import pandas as pd
import ast
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================

# ==========================================

DATA_DIR = Path(__file__).resolve().parents[1] / 'data'
file_paths = {
    'Train': DATA_DIR / 'politihop_train.tsv',
    'Dev': DATA_DIR / 'politihop_valid.tsv',
    'Test': DATA_DIR / 'politihop_test.tsv',
}

dfs = []
for split_name, path in file_paths.items():
    try:
        temp_df = pd.read_csv(path, sep='\t')
        temp_df['Dataset_Split'] = split_name
        dfs.append(temp_df)
    except FileNotFoundError:
        print(f"Warning: data file not found: {path}")


combined_df = pd.concat(dfs, ignore_index=True)

# ==========================================

# ==========================================

combined_df['Claim_Word_Count'] = combined_df['statement'].apply(lambda x: len(str(x).split()))


def parse_evidence_length(evidence_str):
    try:
        sentences = ast.literal_eval(evidence_str)
        return len(" ".join(sentences).split())
    except:
        return 0
combined_df['Evidence_Word_Count'] = combined_df['ruling'].apply(parse_evidence_length)

# ==========================================

# ==========================================
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
fig, axes = plt.subplots(2, 2, figsize=(16, 11))
split_palette = {'Train': '#66b3ff', 'Dev': '#ffcc99', 'Test': '#ff9999'}


sns.countplot(data=combined_df, x='Dataset_Split', order=['Train', 'Dev', 'Test'],
              palette=split_palette, ax=axes[0, 0])
axes[0, 0].set_title('1. Dataset Size Comparison', fontweight='bold', pad=15)
axes[0, 0].set_xlabel('Split')
axes[0, 0].set_ylabel('Number of Claims')




existing_labels = combined_df['annotated_label'].dropna().unique().tolist()
ideal_order = ['true', 'half-true', 'false']
label_order = [l for l in ideal_order if l in existing_labels]

sns.countplot(data=combined_df, x='annotated_label', hue='Dataset_Split', order=label_order,
              palette=split_palette, ax=axes[0, 1])
axes[0, 1].set_title('2. Label Distribution Across Splits', fontweight='bold', pad=15)
axes[0, 1].set_xlabel('Annotated Label')
axes[0, 1].set_ylabel('Count')


sns.boxplot(data=combined_df, x='Dataset_Split', y='Claim_Word_Count', order=['Train', 'Dev', 'Test'],
            palette=split_palette, ax=axes[1, 0])
axes[1, 0].set_title('3. Claim Length Distribution Across Splits', fontweight='bold', pad=15)
axes[1, 0].set_xlabel('Split')
axes[1, 0].set_ylabel('Claim Word Count')



sns.boxplot(data=combined_df, x='Dataset_Split', y='Evidence_Word_Count', order=['Train', 'Dev', 'Test'],
            palette=split_palette, ax=axes[1, 1])
axes[1, 1].set_title('4. Evidence Pool Length Across Splits', fontweight='bold', pad=15)
axes[1, 1].set_xlabel('Split')
axes[1, 1].set_ylabel('Evidence Pool Word Count')

plt.tight_layout(pad=3.0, h_pad=3.0, w_pad=2.0)
plt.show()

# ==========================================

# ==========================================
print("\n" + "="*50)
print("Train/validation/test distribution audit")
print("="*50)
print("1. Split sizes:")
print(combined_df['Dataset_Split'].value_counts())

print("\n2. Mean evidence-pool length (words):")
print(combined_df.groupby('Dataset_Split')['Evidence_Word_Count'].mean().round(1))
print("="*50)
