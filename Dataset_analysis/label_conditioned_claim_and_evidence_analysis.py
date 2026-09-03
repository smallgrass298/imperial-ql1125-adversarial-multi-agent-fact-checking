import pandas as pd
import ast
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / 'data'
df = pd.read_csv(DATA_DIR / 'politihop_train.tsv', sep='\t')



df['Claim_Word_Count'] = df['statement'].apply(lambda x: len(str(x).split()))


def parse_evidence_length(evidence_str):
    try:
        sentences = ast.literal_eval(evidence_str)
        return len(" ".join(sentences).split())
    except:
        return 0
df['Evidence_Word_Count'] = df['ruling'].apply(parse_evidence_length)


def count_evidence(evidence_str):
    try:
        ev_dict = ast.literal_eval(evidence_str)
        count = sum([len(v) for v in ev_dict.values()])
        return count
    except:
        return 0
df['Evidence_Depth'] = df['annotated_evidence'].apply(count_evidence)

# ==========================================


# ==========================================
existing_labels = df['annotated_label'].dropna().unique().tolist()
ideal_order = ['true', 'half-true', 'false']
label_order = [label for label in ideal_order if label in existing_labels]

# ==========================================

# ==========================================
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
fig, axes = plt.subplots(2, 2, figsize=(15, 11))


sns.countplot(data=df, y='annotated_label', order=label_order,
              palette="RdYlGn_r", ax=axes[0, 0])
axes[0, 0].set_title('1. Class Distribution (Truthfulness)', fontweight='bold', pad=15)
axes[0, 0].set_xlabel('Number of Claims')
axes[0, 0].set_ylabel('Annotated Label')


sns.histplot(data=df, x='Claim_Word_Count', bins=25, kde=True, color="mediumpurple", ax=axes[0, 1])
axes[0, 1].set_title('2. Claim Word Count Distribution', fontweight='bold', pad=15)
axes[0, 1].set_xlabel('Number of Words in Claim')
axes[0, 1].set_ylabel('Frequency')


sns.boxplot(data=df, x='annotated_label', y='Evidence_Word_Count', order=label_order,
            palette="RdYlGn_r", ax=axes[1, 0])
axes[1, 0].set_title('3. Article Length vs. Truthfulness', fontweight='bold', pad=15)
axes[1, 0].set_xlabel('Annotated Label')
axes[1, 0].set_ylabel('Words Required to Fact-check (Ruling)')
axes[1, 0].tick_params(axis='x', rotation=0)


sns.barplot(data=df, x='annotated_label', y='Evidence_Depth', order=label_order,
            palette="RdYlGn_r", errorbar=None, ax=axes[1, 1])
axes[1, 1].set_title('4. Avg. Multi-hop Depth vs. Truthfulness', fontweight='bold', pad=15)
axes[1, 1].set_xlabel('Annotated Label')
axes[1, 1].set_ylabel('Avg. Required Sentences (Hops)')
axes[1, 1].tick_params(axis='x', rotation=0)

plt.tight_layout(pad=3.0, h_pad=3.0, w_pad=2.0)
plt.show()
