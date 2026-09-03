"""
Hybrid Baseline Investigation (June 3-7 task)
=============================================

Goal: replace the ad-hoc "frozen-BERT + RandomForest" hybrid (old 3_Text.py) with a
clean, controlled baseline suite that can ACTUALLY explain why fusion did/does not help,
and fix a silent data bug shared by the original 1/2/3 scripts.

This script does NOT touch the original 1_NonText.py / 2_TextOnly.py / 3_Text.py or the
dataset. It only reads the .tsv files and prints results to stdout.

What it runs
------------
B1  Non-text RandomForest on LEAK-FREE features only (no oracle hops/evidence_count,
    which are derived from human annotations unavailable at test time).
B2  Fine-tuned BERT reading statement + ruling (evidence pool).
B3  Same fine-tuned BERT (identical backbone/head) PLUS the non-text features injected
    end-to-end. B3 differs from B2 by EXACTLY ONE variable: feature injection.
    => a clean controlled ablation that isolates the effect of fusion.

Statistical test
-----------------
McNemar's exact test on the paired B2 vs B3 test predictions: is the fusion difference
real or just noise?

Label source
------------
This script uses the dataset's official 3-class veracity label, `annotated_label`
(True / Half-True / False), exactly as defined by the PolitiHop paper (Ostrowski et al.,
2020), where the label set is {True, False, Half-True}. These labels were assigned by the
annotators based on the evidence chain, not mechanically folded from the 6-tier
PolitiFact rating, so all 592 train / 200 test rows are kept. The primary metric is
Macro F1, also following the original paper.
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             classification_report)
from scipy.stats import binomtest
from tqdm import tqdm

# --------------------------------------------------------------------------------------
# 0. Reproducibility & config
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
DATA_DIR = os.path.join(os.path.dirname(DATA_DIR), 'data')  # ../data relative to baseline/
# Fall back to current dir if data sits next to the script
TRAIN_PATH = os.path.join(DATA_DIR, 'politihop_train.tsv')
TEST_PATH = os.path.join(DATA_DIR, 'politihop_test.tsv')
if not os.path.exists(TRAIN_PATH):
    DATA_DIR = os.getcwd()
    TRAIN_PATH = os.path.join(DATA_DIR, 'politihop_train.tsv')
    TEST_PATH = os.path.join(DATA_DIR, 'politihop_test.tsv')

MODEL_NAME = 'bert-base-uncased'
MAX_LEN = 256          # statement + ruling; ruling is long, 256 balances speed/coverage
BATCH_SIZE = 16
EPOCHS = 4
LR = 2e-5

TARGET_NAMES = ['True', 'Half-True', 'False']   # indices 0,1,2


# --------------------------------------------------------------------------------------
# 1. Label mapping: use the dataset's official 3-class `annotated_label`
#    (True / Half-True / False) -> indices 0 / 1 / 2.
# --------------------------------------------------------------------------------------
ANNOTATED_LABEL_MAP = {'true': 0, 'half-true': 1, 'false': 2}


# --------------------------------------------------------------------------------------
# 2. Leak-free non-text feature extraction
#    Only style/metadata features available at inference time. NO hops / evidence_count
#    (those come from human-annotated annotated_evidence = oracle leakage).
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


NONTEXT_COLS = ['claim_len', 'char_len', 'avg_word_len', 'num_digits',
                'num_exclaim', 'num_question', 'num_caps_words', 'author_encoded']


# --------------------------------------------------------------------------------------
# 3. Ruling cleaning: parse the sentence-list JSON, strip explicit verdict sentences
#    (~9% contain "we rate ..." which would leak the answer), join into one text block.
# --------------------------------------------------------------------------------------
VERDICT_RE = re.compile(r'\b(we rate|our ruling|rate this|rate the claim|pants on fire)\b',
                        re.IGNORECASE)


def clean_ruling(raw):
    try:
        sents = json.loads(raw)
        if not isinstance(sents, list):
            sents = [str(raw)]
    except Exception:
        sents = [str(raw)]
    kept = [s for s in sents if not VERDICT_RE.search(str(s))]
    return ' '.join(str(s) for s in kept)


# --------------------------------------------------------------------------------------
# 4. Unified data loading
# --------------------------------------------------------------------------------------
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
# 5. Metrics helper (matches the supervisor's required outputs)
# --------------------------------------------------------------------------------------
def report(name, y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    p = precision_score(y_true, y_pred, average='micro', zero_division=0)
    r = recall_score(y_true, y_pred, average='micro', zero_division=0)
    f = f1_score(y_true, y_pred, average='micro', zero_division=0)
    print("\n" + "=" * 50)
    print(f"### {name} ###")
    print(f"Overall Precision: {p:.4f}")
    print(f"Overall Recall:    {r:.4f}")
    print(f"Overall Micro F1:  {f:.4f}")
    print("-" * 50)
    for i, lbl in enumerate(TARGET_NAMES):
        f_i = f1_score((y_true == i).astype(int), (y_pred == i).astype(int),
                       zero_division=0)
        n_i = int((y_true == i).sum())
        print(f"Micro F1 for {lbl:10} (n={n_i:3d}): {f_i:.4f}")
    print("=" * 50)
    print(classification_report(y_true, y_pred, target_names=TARGET_NAMES,
                                zero_division=0))
    return f


# --------------------------------------------------------------------------------------
# 6. BERT models. B2 = text only; B3 = text + injected non-text features.
#    Both share the SAME backbone & training recipe -> only the feature head differs.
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
    """Fine-tuned BERT. If n_feats > 0, concatenate non-text features to [CLS] before
    the final classification layer (end-to-end trained)."""
    def __init__(self, model_name, n_classes=3, n_feats=0):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.n_feats = n_feats
        self.classifier = nn.Linear(hidden + n_feats, n_classes)

    def forward(self, input_ids, attention_mask, feats=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]          # [CLS] token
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
# 7. McNemar exact test (paired predictions, same test set)
# --------------------------------------------------------------------------------------
def mcnemar(y_true, pred_a, pred_b, name_a, name_b):
    y_true = np.asarray(y_true)
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)
    b = int(np.sum(correct_a & ~correct_b))   # A right, B wrong
    c = int(np.sum(~correct_a & correct_b))   # A wrong, B right
    n = b + c
    print("\n" + "#" * 50)
    print(f"McNemar test: {name_a}  vs  {name_b}")
    print(f"  {name_a} right & {name_b} wrong (b): {b}")
    print(f"  {name_a} wrong & {name_b} right (c): {c}")
    if n == 0:
        print("  models make identical errors; no discriminating samples.")
        print("#" * 50)
        return
    # exact binomial test on the discordant pairs (p=0.5 under H0)
    p = binomtest(b, n, 0.5).pvalue
    print(f"  discordant pairs: {n} | exact p-value: {p:.4f}")
    if p < 0.05:
        winner = name_b if c > b else name_a
        print(f"  => significant (p<0.05): {winner} is genuinely better.")
    else:
        print("  => NOT significant: the gap is within random noise.")
    print("#" * 50)


# --------------------------------------------------------------------------------------
# 8. Main pipeline
# --------------------------------------------------------------------------------------
def main():
    print("\nLabel source: dataset official `annotated_label` (3-class)")

    train_df = load_split(TRAIN_PATH)
    test_df = load_split(TEST_PATH)
    print(f"Train samples: {len(train_df)} | Test samples: {len(test_df)}")
    print(f"Train label dist: {dict(train_df['label'].value_counts().sort_index())}")
    print(f"Test  label dist: {dict(test_df['label'].value_counts().sort_index())}")

    # ---- encode author consistently across splits ----
    le = LabelEncoder()
    le.fit(pd.concat([train_df['author'], test_df['author']]).astype(str))
    train_df['author_encoded'] = le.transform(train_df['author'].astype(str))
    test_df['author_encoded'] = le.transform(test_df['author'].astype(str))

    y_train = train_df['label'].values
    y_test = test_df['label'].values

    # class weights to counter imbalance (used by both BERT models)
    counts = np.bincount(y_train, minlength=3).astype(np.float32)
    class_weights = torch.tensor(len(y_train) / (3.0 * np.maximum(counts, 1)),
                                 dtype=torch.float32)

    # scale non-text features (helps the injected-feature head; RF is scale-invariant
    # but we keep one scaler so B1 and B3 use identical feature values)
    scaler = StandardScaler()
    X_train_feat = scaler.fit_transform(train_df[NONTEXT_COLS].values)
    X_test_feat = scaler.transform(test_df[NONTEXT_COLS].values)

    # ================= B1: leak-free non-text RandomForest =================
    rf = RandomForestClassifier(n_estimators=300, random_state=SEED,
                                class_weight='balanced')
    rf.fit(X_train_feat, y_train)
    pred_b1 = rf.predict(X_test_feat)
    report("B1  Non-text RandomForest (leak-free features)", y_test, pred_b1)
    importances = pd.Series(rf.feature_importances_, index=NONTEXT_COLS)
    print("Feature importance:")
    print(importances.sort_values(ascending=False).to_string())

    # ================= B2: fine-tuned BERT, statement + ruling =================
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds_text = FactDataset(train_df['bert_input'], None, y_train, tokenizer, MAX_LEN)
    test_ds_text = FactDataset(test_df['bert_input'], None, y_test, tokenizer, MAX_LEN)
    print("\nTraining B2 (BERT: statement + ruling)...")
    model_b2 = train_bert(train_ds_text, n_feats=0, class_weights=class_weights)
    pred_b2 = predict_bert(model_b2, test_ds_text)
    report("B2  Fine-tuned BERT (statement + ruling)", y_test, pred_b2)

    # ================= B3: same BERT + injected non-text features =================
    train_ds_fuse = FactDataset(train_df['bert_input'], X_train_feat, y_train,
                                tokenizer, MAX_LEN)
    test_ds_fuse = FactDataset(test_df['bert_input'], X_test_feat, y_test,
                               tokenizer, MAX_LEN)
    print("\nTraining B3 (BERT + injected non-text features)...")
    model_b3 = train_bert(train_ds_fuse, n_feats=len(NONTEXT_COLS),
                          class_weights=class_weights)
    pred_b3 = predict_bert(model_b3, test_ds_fuse)
    report("B3  Fine-tuned BERT + non-text features (fusion)", y_test, pred_b3)

    # ================= Statistical test: is B2 vs B3 difference real? =================
    mcnemar(y_test, pred_b2, pred_b3, "B2(text)", "B3(fusion)")

    # ---- compact summary table ----
    print("\n\n" + "=" * 50)
    print("SUMMARY (Micro F1)")
    print("=" * 50)
    for nm, pr in [("B1 Non-text RF", pred_b1),
                   ("B2 BERT text", pred_b2),
                   ("B3 BERT fusion", pred_b3)]:
        print(f"  {nm:18}: {f1_score(y_test, pr, average='micro'):.4f}")
    print("=" * 50)


if __name__ == '__main__':
    main()
