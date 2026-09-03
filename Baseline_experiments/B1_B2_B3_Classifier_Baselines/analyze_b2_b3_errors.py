"""
B2 vs B3 Qualitative Error Analysis (supervisor's request)
==========================================================

Goal: go beyond the aggregate Macro F1 and *manually debug* where the text-only
BERT (B2) and the fusion model (B3) fail, to explain WHY B3 > B2 with concrete
examples rather than only numbers.

This script:
  1. Re-trains B2 and B3 with the EXACT same recipe as 4_HybridInvestigation.py
     (same label, same input, same hyperparameters, same seed) for comparability.
  2. Exports per-sample predictions to a CSV:
       article_id, statement, true_label, B2_pred, B3_pred,
       B2_correct, B3_correct, category (B3_fixes_B2 / both_wrong / both_right /
       B3_breaks_B2), claim_len
  3. Prints an automatic error breakdown:
       - confusion matrices for B2 and B3
       - the "B3 fixes B2" set (explains why B3 is better)
       - the "both wrong" set (shared hard cases)
       - simple error categorisation by claim length and true class

The CSV is meant to be opened and read by hand for the qualitative part
(Error Categorization, Confusion-Matrix Deep-Dive, Golden-Set Comparison).

Conventions identical to 4_HybridInvestigation.py:
  - Label: annotated_label (3-class)
  - Input: statement + ruling (verdict sentences filtered)
  - bert-base-uncased, MAX_LEN=256, BATCH=16, EPOCHS=4, LR=2e-5, SEED=42
"""

import os
import re
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from tqdm import tqdm

# --------------------------------------------------------------------------------------
# Config (identical to 4_HybridInvestigation.py)
# --------------------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print(f"Using device: {device}")

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(DATA_DIR), 'data')
TRAIN_PATH = os.path.join(DATA_DIR, 'politihop_train.tsv')
TEST_PATH = os.path.join(DATA_DIR, 'politihop_test.tsv')
if not os.path.exists(TRAIN_PATH):
    DATA_DIR = os.getcwd()
    TRAIN_PATH = os.path.join(DATA_DIR, 'politihop_train.tsv')
    TEST_PATH = os.path.join(DATA_DIR, 'politihop_test.tsv')

MODEL_NAME = 'bert-base-uncased'
MAX_LEN = 256
BATCH_SIZE = 16
EPOCHS = 4
LR = 2e-5

TARGET_NAMES = ['True', 'Half-True', 'False']
ANNOTATED_LABEL_MAP = {'true': 0, 'half-true': 1, 'false': 2}

VERDICT_RE = re.compile(r'\b(we rate|our ruling|rate this|rate the claim|pants on fire)\b',
                        re.IGNORECASE)

NONTEXT_COLS = ['claim_len', 'char_len', 'avg_word_len', 'num_digits',
                'num_exclaim', 'num_question', 'num_caps_words', 'author_encoded']


# --------------------------------------------------------------------------------------
# Data loading (identical to 4_HybridInvestigation.py)
# --------------------------------------------------------------------------------------
def extract_nontext_features(df):
    s = df['statement'].astype(str)
    feats = pd.DataFrame(index=df.index)
    feats['claim_len'] = s.apply(lambda x: len(x.split()))
    feats['char_len'] = s.apply(len)
    feats['avg_word_len'] = s.apply(lambda x: np.mean([len(w) for w in x.split()]) if x.split() else 0.0)
    feats['num_digits'] = s.apply(lambda x: sum(c.isdigit() for c in x))
    feats['num_exclaim'] = s.apply(lambda x: x.count('!'))
    feats['num_question'] = s.apply(lambda x: x.count('?'))
    feats['num_caps_words'] = s.apply(lambda x: sum(1 for w in x.split() if len(w) > 1 and w.isupper()))
    return feats


def clean_ruling(raw):
    try:
        sents = json.loads(raw)
        if not isinstance(sents, list):
            sents = [str(raw)]
    except Exception:
        sents = [str(raw)]
    kept = [s for s in sents if not VERDICT_RE.search(str(s))]
    return ' '.join(str(s) for s in kept)


def load_split(path):
    df = pd.read_csv(path, sep='\t')
    df['label'] = df['annotated_label'].astype(str).str.lower().map(ANNOTATED_LABEL_MAP)
    df = df[~df['label'].isna()].copy()
    df['label'] = df['label'].astype(int)
    df['ruling_clean'] = df['ruling'].apply(clean_ruling)
    df['bert_input'] = df['statement'].astype(str) + ' [SEP] ' + df['ruling_clean']
    nontext = extract_nontext_features(df)
    for c in nontext.columns:
        df[c] = nontext[c]
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Model (identical to 4_HybridInvestigation.py)
# --------------------------------------------------------------------------------------
class FactDataset(Dataset):
    def __init__(self, texts, feats, labels, tokenizer, max_len):
        self.texts = list(texts)
        self.feats = np.asarray(feats, dtype=np.float32) if feats is not None else None
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tokenizer(str(self.texts[i]), add_special_tokens=True,
                             max_length=self.max_len, padding='max_length',
                             truncation=True, return_tensors='pt')
        item = {
            'input_ids': enc['input_ids'].flatten(),
            'attention_mask': enc['attention_mask'].flatten(),
            'labels': torch.tensor(self.labels[i], dtype=torch.long),
        }
        if self.feats is not None:
            item['feats'] = torch.tensor(self.feats[i], dtype=torch.float32)
        return item


class BertClassifier(nn.Module):
    def __init__(self, model_name, n_classes=3, n_feats=0):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.n_feats = n_feats
        self.classifier = nn.Linear(hidden + n_feats, n_classes)

    def forward(self, input_ids, attention_mask, feats=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        cls = self.dropout(cls)
        if self.n_feats > 0 and feats is not None:
            cls = torch.cat([cls, feats], dim=1)
        return self.classifier(cls)


def train_bert(train_ds, n_feats, class_weights):
    model = BertClassifier(MODEL_NAME, n_classes=3, n_feats=n_feats).to(device)
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = AdamW(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device))
    model.train()
    for epoch in range(EPOCHS):
        total = 0.0
        loop = tqdm(loader, desc=f"  epoch {epoch + 1}/{EPOCHS}")
        for batch in loop:
            optimizer.zero_grad()
            feats = batch['feats'].to(device) if 'feats' in batch else None
            logits = model(batch['input_ids'].to(device),
                           batch['attention_mask'].to(device), feats)
            loss = loss_fn(logits, batch['labels'].to(device))
            loss.backward()
            optimizer.step()
            total += loss.item()
            loop.set_postfix(loss=loss.item())
        print(f"    avg loss: {total / len(loader):.4f}")
    return model


@torch.no_grad()
def predict_bert(model, ds):
    model.eval()
    loader = DataLoader(ds, batch_size=BATCH_SIZE)
    preds = []
    for batch in loader:
        feats = batch['feats'].to(device) if 'feats' in batch else None
        logits = model(batch['input_ids'].to(device),
                       batch['attention_mask'].to(device), feats)
        preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
    return np.array(preds)


# --------------------------------------------------------------------------------------
# Main: train B2/B3, export per-sample predictions, analyse errors
# --------------------------------------------------------------------------------------
def main():
    train_df = load_split(TRAIN_PATH)
    test_df = load_split(TEST_PATH)
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")

    le = LabelEncoder()
    le.fit(pd.concat([train_df['author'], test_df['author']]).astype(str))
    train_df['author_encoded'] = le.transform(train_df['author'].astype(str))
    test_df['author_encoded'] = le.transform(test_df['author'].astype(str))

    y_train = train_df['label'].values
    y_test = test_df['label'].values

    counts = np.bincount(y_train, minlength=3).astype(np.float32)
    class_weights = torch.tensor(len(y_train) / (3.0 * np.maximum(counts, 1)),
                                 dtype=torch.float32)

    scaler = StandardScaler()
    X_train_feat = scaler.fit_transform(train_df[NONTEXT_COLS].values)
    X_test_feat = scaler.transform(test_df[NONTEXT_COLS].values)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # ---- B2: text only ----
    print("\nTraining B2 (BERT: statement + ruling)...")
    train_ds_text = FactDataset(train_df['bert_input'], None, y_train, tokenizer, MAX_LEN)
    test_ds_text = FactDataset(test_df['bert_input'], None, y_test, tokenizer, MAX_LEN)
    model_b2 = train_bert(train_ds_text, n_feats=0, class_weights=class_weights)
    pred_b2 = predict_bert(model_b2, test_ds_text)

    # ---- B3: text + features ----
    print("\nTraining B3 (BERT + injected non-text features)...")
    train_ds_fuse = FactDataset(train_df['bert_input'], X_train_feat, y_train, tokenizer, MAX_LEN)
    test_ds_fuse = FactDataset(test_df['bert_input'], X_test_feat, y_test, tokenizer, MAX_LEN)
    model_b3 = train_bert(train_ds_fuse, n_feats=len(NONTEXT_COLS), class_weights=class_weights)
    pred_b3 = predict_bert(model_b3, test_ds_fuse)

    # ---- Build per-sample dataframe ----
    out = pd.DataFrame({
        'article_id': test_df.get('article_id', pd.Series(range(len(test_df)))),
        'statement': test_df['statement'],
        'claim_len': test_df['claim_len'],
        'author': test_df['author'],
        'true_label': [TARGET_NAMES[i] for i in y_test],
        'B2_pred': [TARGET_NAMES[i] for i in pred_b2],
        'B3_pred': [TARGET_NAMES[i] for i in pred_b3],
    })
    out['B2_correct'] = (pred_b2 == y_test)
    out['B3_correct'] = (pred_b3 == y_test)

    def categorise(r):
        if r['B2_correct'] and r['B3_correct']:
            return 'both_right'
        if not r['B2_correct'] and not r['B3_correct']:
            return 'both_wrong'
        if not r['B2_correct'] and r['B3_correct']:
            return 'B3_fixes_B2'
        return 'B3_breaks_B2'
    out['category'] = out.apply(categorise, axis=1)

    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'b2_b3_predictions.csv')
    out.to_csv(csv_path, index=False)
    print(f"\nPer-sample predictions saved to: {csv_path}")

    # ---- Aggregate metrics ----
    print("\n" + "=" * 60)
    print("Macro F1 — B2: {:.4f} | B3: {:.4f}".format(
        f1_score(y_test, pred_b2, average='macro'),
        f1_score(y_test, pred_b3, average='macro')))
    print("=" * 60)

    print("\nConfusion Matrix B2 (rows=true, cols=pred) [T, H, F]:")
    print(confusion_matrix(y_test, pred_b2, labels=[0, 1, 2]))
    print("\nConfusion Matrix B3 (rows=true, cols=pred) [T, H, F]:")
    print(confusion_matrix(y_test, pred_b3, labels=[0, 1, 2]))

    # ---- Category breakdown ----
    print("\n" + "=" * 60)
    print("Category breakdown (how B2 and B3 differ):")
    print(out['category'].value_counts().to_string())
    print("=" * 60)

    # ---- The set that explains "why B3 > B2" ----
    fixes = out[out['category'] == 'B3_fixes_B2']
    print(f"\n### B3 FIXES B2 ({len(fixes)} cases) — these explain why B3 is better ###")
    for _, r in fixes.iterrows():
        print(f"  [true={r['true_label']:9} B2={r['B2_pred']:9} -> B3={r['B3_pred']:9}] "
              f"(len={r['claim_len']:3d}) {r['statement'][:90]}")

    breaks = out[out['category'] == 'B3_breaks_B2']
    print(f"\n### B3 BREAKS B2 ({len(breaks)} cases) — regressions introduced by features ###")
    for _, r in breaks.iterrows():
        print(f"  [true={r['true_label']:9} B2={r['B2_pred']:9} -> B3={r['B3_pred']:9}] "
              f"(len={r['claim_len']:3d}) {r['statement'][:90]}")

    # ---- Error categorisation by claim length & true class (shared hard cases) ----
    both_wrong = out[out['category'] == 'both_wrong']
    print(f"\n### BOTH WRONG ({len(both_wrong)} cases) — shared hard cases ###")
    print("By true class:")
    print(both_wrong['true_label'].value_counts().to_string())
    print("\nClaim-length buckets (all test vs both_wrong) — is length a factor?")
    bins = [0, 15, 25, 1000]
    labels = ['short(<15)', 'mid(15-25)', 'long(>25)']
    out['len_bucket'] = pd.cut(out['claim_len'], bins=bins, labels=labels)
    both_wrong = out[out['category'] == 'both_wrong']
    print("  all test set:")
    print("   " + out['len_bucket'].value_counts().sort_index().to_string().replace('\n', '\n   '))
    print("  both_wrong:")
    print("   " + both_wrong['len_bucket'].value_counts().sort_index().to_string().replace('\n', '\n   '))

    print("\nDone. Open b2_b3_predictions.csv to read individual cases for the "
          "qualitative write-up.")


if __name__ == '__main__':
    main()
