import pandas as pd
import ast
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / 'data'
df = pd.read_csv(DATA_DIR / 'politihop_train.tsv', sep='\t')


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


stmt_counts = df['statement'].value_counts()
stmt_groups = df.groupby('statement')['annotated_evidence'].nunique()

single_path_count = 0
diverse_path_count = 0
identical_path_count = 0
anomalies = []

for stmt, count in stmt_counts.items():
    if count == 1:
        single_path_count += 1
    else:
        if stmt_groups[stmt] > 1:
            diverse_path_count += 1
        else:
            identical_path_count += 1
            subset = df[df['statement'] == stmt]
            anomalies.append({
                'statement': stmt,
                'indices': subset.index.tolist(),
                'article_ids': subset['article_id'].tolist()
            })

# ==========================================

# ==========================================
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
fig, axes = plt.subplots(2, 2, figsize=(15, 11))



red_outliers = dict(marker='o', markerfacecolor='red', markersize=4, alpha=0.5, linestyle='none')
sns.boxplot(data=df, y='Evidence_Word_Count', color="lightsteelblue", flierprops=red_outliers, ax=axes[0, 0])
axes[0, 0].set_title('A: Evidence Pool Word Count (Red = Outliers)', fontweight='bold', pad=15)
axes[0, 0].set_ylabel('Word Count')


top_speakers = df['author'].value_counts().head(10).reset_index()
top_speakers.columns = ['Speaker', 'Count']
sns.barplot(data=top_speakers, x='Count', y='Speaker', hue='Speaker', legend=False, palette="mako", ax=axes[0, 1])
axes[0, 1].set_title('B: Top 10 Sources of Claims', fontweight='bold', pad=15)
axes[0, 1].set_xlabel('Number of Claims')
axes[0, 1].set_ylabel('')


depth_df = df[df['Evidence_Depth'] > 0]
sns.countplot(data=depth_df, x='Evidence_Depth', hue='Evidence_Depth', legend=False, palette="YlOrBr", ax=axes[1, 0])
axes[1, 0].set_title('C: Multi-hop Depth (Required Sentences)', fontweight='bold', pad=15)
axes[1, 0].set_xlabel('Number of Sentences Required for Proof')
axes[1, 0].set_ylabel('Frequency')


labels = [
    f'Diverse Paths\n(Different Logic)\n{diverse_path_count} Claims',
    f'Single Path\n(Annotated Once)\n{single_path_count} Claims',
    f'Identical Paths\n(Anomalies)\n{identical_path_count} Claims'
]
sizes = [diverse_path_count, single_path_count, identical_path_count]
colors = ['#66b3ff', '#ffcc99', '#ff9999']
explode = (0.05, 0, 0.2)

axes[1, 1].pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
        shadow=False, startangle=140, textprops={'fontsize': 11})
axes[1, 1].axis('equal')

axes[1, 1].set_title('D: Global Reasoning Path Distribution', fontweight='bold', pad=30)


plt.tight_layout(pad=3.0, h_pad=3.0, w_pad=2.0)
plt.show()


print("\n" + "="*50)
print("Evidence annotation-path analysis")
print("="*50)
print(f"1. Claims with one annotation path: {single_path_count}")
print(f"2. Claims with distinct alternative paths: {diverse_path_count}")
print(f"3. Repeated claims with identical paths: {identical_path_count}")
