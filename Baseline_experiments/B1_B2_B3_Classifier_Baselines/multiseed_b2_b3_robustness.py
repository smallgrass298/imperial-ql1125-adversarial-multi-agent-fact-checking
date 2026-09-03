"""
Multi-Seed Experiment: B2 vs B3 across 3 random seeds
=====================================================

Goal: Address the supervisor's request to run 3 experiments showing whether B3
(BERT + non-text features) consistently outperforms B2 (BERT text-only), as a
more intuitive alternative to McNemar's test.

Design:
- Run B2 and B3 with 3 different random seeds (42, 123, 456)
- Report Macro F1 and per-class F1 for each run
- Summarise in a comparison table

All conventions from 4_HybridInvestigation.py are preserved:
- Label: annotated_label (3-class)
- Input: statement + ruling (verdict sentences filtered)
- Primary metric: Macro F1
- No oracle features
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
from sklearn.metrics import f1_score, classification_report
from tqdm import tqdm

# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------
SEEDS = [42, 123, 456]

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

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')


# --------------------------------------------------------------------------------------
# Data loading (same as 4_HybridInvestigation.py)
# --------------------------------------------------------------------------------------
VERDICT_RE = re.compile(r'\b(we rate|our ruling|rate this|rate the claim|pants on fire)\b',
                        re.IGNORECASE)

NONTEXT_COLS = ['claim_len', 'char_len', 'avg_word_len', 'num_digits',
                'num_exclaim', 'num_question', 'num_caps_words', 'author_encoded']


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
# Model (same architecture as 4_HybridInvestigation.py)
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


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_bert(train_ds, n_feats, class_weights, seed):
    set_seed(seed)
    model = BertClassifier(MODEL_NAME, n_classes=3, n_feats=n_feats).to(device)
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = AdamW(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device))
    model.train()
    for epoch in range(EPOCHS):
        total = 0.0
        loop = tqdm(loader, desc=f"  epoch {epoch+1}/{EPOCHS}", leave=False)
        for batch in loop:
            optimizer.zero_grad()
            feats = batch['feats'].to(device) if 'feats' in batch else None
            logits = model(batch['input_ids'].to(device),
                           batch['attention_mask'].to(device), feats)
            loss = loss_fn(logits, batch['labels'].to(device))
            loss.backward()
            optimizer.step()
            total += loss.item()
            loop.set_postfix(loss=f"{loss.item():.3f}")
        print(f"    epoch {epoch+1}/{EPOCHS} avg loss: {total/len(loader):.4f}")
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
# Main
# --------------------------------------------------------------------------------------
def main():
    print(f"Using device: {device}")
    print(f"Seeds: {SEEDS}")
    print("=" * 60)

    # Load data once (deterministic)
    train_df = load_split(TRAIN_PATH)
    test_df = load_split(TEST_PATH)
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    print(f"Test label dist: {dict(test_df['label'].value_counts().sort_index())}")

    # Encode author
    le = LabelEncoder()
    le.fit(pd.concat([train_df['author'], test_df['author']]).astype(str))
    train_df['author_encoded'] = le.transform(train_df['author'].astype(str))
    test_df['author_encoded'] = le.transform(test_df['author'].astype(str))

    y_train = train_df['label'].values
    y_test = test_df['label'].values

    # Class weights
    counts = np.bincount(y_train, minlength=3).astype(np.float32)
    class_weights = torch.tensor(len(y_train) / (3.0 * np.maximum(counts, 1)),
                                 dtype=torch.float32)

    # Scale features
    scaler = StandardScaler()
    X_train_feat = scaler.fit_transform(train_df[NONTEXT_COLS].values)
    X_test_feat = scaler.transform(test_df[NONTEXT_COLS].values)

    # Tokenizer (loaded once)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Storage for results
    results_b2 = []
    results_b3 = []

    for seed in SEEDS:
        print(f"\n{'#' * 60}")
        print(f"# SEED = {seed}")
        print(f"{'#' * 60}")

        # ---- B2: BERT text-only ----
        print(f"\n  Training B2 (text-only) with seed={seed}...")
        train_ds_text = FactDataset(train_df['bert_input'], None, y_train,
                                    tokenizer, MAX_LEN)
        test_ds_text = FactDataset(test_df['bert_input'], None, y_test,
                                   tokenizer, MAX_LEN)
        model_b2 = train_bert(train_ds_text, n_feats=0,
                              class_weights=class_weights, seed=seed)
        pred_b2 = predict_bert(model_b2, test_ds_text)

        macro_b2 = f1_score(y_test, pred_b2, average='macro')
        micro_b2 = f1_score(y_test, pred_b2, average='micro')
        per_class_b2 = f1_score(y_test, pred_b2, average=None)

        print(f"\n  B2 Results (seed={seed}):")
        print(f"    Macro F1: {macro_b2:.4f} | Micro F1: {micro_b2:.4f}")
        print(f"    Per-class F1: True={per_class_b2[0]:.3f}, "
              f"Half-True={per_class_b2[1]:.3f}, False={per_class_b2[2]:.3f}")
        print(classification_report(y_test, pred_b2, target_names=TARGET_NAMES,
                                    zero_division=0))

        results_b2.append({
            'seed': seed,
            'macro_f1': macro_b2,
            'micro_f1': micro_b2,
            'f1_true': per_class_b2[0],
            'f1_half': per_class_b2[1],
            'f1_false': per_class_b2[2],
        })

        # ---- B3: BERT + features ----
        print(f"\n  Training B3 (text + features) with seed={seed}...")
        train_ds_fuse = FactDataset(train_df['bert_input'], X_train_feat, y_train,
                                    tokenizer, MAX_LEN)
        test_ds_fuse = FactDataset(test_df['bert_input'], X_test_feat, y_test,
                                   tokenizer, MAX_LEN)
        model_b3 = train_bert(train_ds_fuse, n_feats=len(NONTEXT_COLS),
                              class_weights=class_weights, seed=seed)
        pred_b3 = predict_bert(model_b3, test_ds_fuse)

        macro_b3 = f1_score(y_test, pred_b3, average='macro')
        micro_b3 = f1_score(y_test, pred_b3, average='micro')
        per_class_b3 = f1_score(y_test, pred_b3, average=None)

        print(f"\n  B3 Results (seed={seed}):")
        print(f"    Macro F1: {macro_b3:.4f} | Micro F1: {micro_b3:.4f}")
        print(f"    Per-class F1: True={per_class_b3[0]:.3f}, "
              f"Half-True={per_class_b3[1]:.3f}, False={per_class_b3[2]:.3f}")
        print(classification_report(y_test, pred_b3, target_names=TARGET_NAMES,
                                    zero_division=0))

        results_b3.append({
            'seed': seed,
            'macro_f1': macro_b3,
            'micro_f1': micro_b3,
            'f1_true': per_class_b3[0],
            'f1_half': per_class_b3[1],
            'f1_false': per_class_b3[2],
        })

        # Free GPU memory between seeds
        del model_b2, model_b3
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- Summary ----
    print("\n\n" + "=" * 70)
    print("SUMMARY: B2 vs B3 across 3 seeds")
    print("=" * 70)
    print(f"{'Seed':<6} | {'B2 Macro F1':<12} | {'B3 Macro F1':<12} | {'Δ (B3-B2)':<10} | {'B3 wins?'}")
    print("-" * 70)
    wins = 0
    for r2, r3 in zip(results_b2, results_b3):
        delta = r3['macro_f1'] - r2['macro_f1']
        win = "yes" if delta > 0 else "no"
        if delta > 0:
            wins += 1
        print(f"{r2['seed']:<6} | {r2['macro_f1']:<12.4f} | {r3['macro_f1']:<12.4f} | "
              f"{delta:<+10.4f} | {win}")
    print("-" * 70)

    avg_b2 = np.mean([r['macro_f1'] for r in results_b2])
    avg_b3 = np.mean([r['macro_f1'] for r in results_b3])
    std_b2 = np.std([r['macro_f1'] for r in results_b2])
    std_b3 = np.std([r['macro_f1'] for r in results_b3])

    print(f"\nB2 average Macro F1: {avg_b2:.4f} ± {std_b2:.4f}")
    print(f"B3 average Macro F1: {avg_b3:.4f} ± {std_b3:.4f}")
    print(f"B3 wins in {wins}/{len(SEEDS)} runs")

    if wins == len(SEEDS):
        print("\n=> B3 consistently outperforms B2 across all seeds.")
    elif wins > 0:
        print(f"\n=> B3 outperforms B2 in {wins}/{len(SEEDS)} runs (mixed evidence).")
    else:
        print("\n=> B3 does NOT outperform B2 in any run.")

    # Per-class average
    print("\n\nPer-class F1 averages:")
    print(f"{'Model':<6} | {'True':<8} | {'Half-True':<10} | {'False':<8}")
    print("-" * 40)
    print(f"{'B2':<6} | {np.mean([r['f1_true'] for r in results_b2]):<8.3f} | "
          f"{np.mean([r['f1_half'] for r in results_b2]):<10.3f} | "
          f"{np.mean([r['f1_false'] for r in results_b2]):<8.3f}")
    print(f"{'B3':<6} | {np.mean([r['f1_true'] for r in results_b3]):<8.3f} | "
          f"{np.mean([r['f1_half'] for r in results_b3]):<10.3f} | "
          f"{np.mean([r['f1_false'] for r in results_b3]):<8.3f}")

    print("\n" + "=" * 70)
    print("Done.")


if __name__ == '__main__':
    main()
