import numpy as np
import pandas as pd
from collections import defaultdict
import random
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# 1. Load and remove IMAGE rows
df = pd.read_csv("prompts.csv")
df_clean = df[df["type"] != "IMAGE"].copy()

df_clean["text"] = (
    df_clean["act"].fillna("")
    + " | "
    + df_clean["type"].fillna("")
    + " | "
    + df_clean["prompt"].fillna("")
)

Print("inputted data")

X = df_clean["text"]
y = df_clean["for_devs"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Single model pipeline: TF-IDF + LinearSVC
model = Pipeline(
    [
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=8000,
                sublinear_tf=True,
                stop_words="english",
            ),
        ),
        ("clf", LinearSVC(C=1.0, class_weight="balanced", random_state=42)),
    ]
)

# 3. Cross-validation & test evaluation stats
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_res = cross_validate(model, X_train, y_train, cv=cv, scoring=["f1", "roc_auc"])

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
decision_scores = model.decision_function(X_test)
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

print(f"5-Fold CV F1:  {cv_res['test_f1'].mean():.4f}")
print(f"5-Fold CV AUC: {cv_res['test_roc_auc'].mean():.4f}")
print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Test F1:       {f1_score(y_test, y_pred):.4f}")
print(f"Test ROC-AUC:  {roc_auc_score(y_test, decision_scores):.4f}")
print(f"Confusion Matrix -> TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}\n")
print(classification_report(y_test, y_pred, target_names=["False", "True"], digits=3))

# 4. Inspect what the model relies on most
terms = np.array(model.named_steps["tfidf"].get_feature_names_out())
weights = model.named_steps["clf"].coef_[0]

print("Top 10 terms for for_devs=True:")
for term, w in zip(terms[np.argsort(weights)[-10:][::-1]], weights[np.argsort(weights)[-10:][::-1]]):
    print(f"  {term:22s} {w:+.3f}")

print("\nTop 10 terms for for_devs=False:")
for term, w in zip(terms[np.argsort(weights)[:10]], weights[np.argsort(weights)[:10]]):
    print(f"  {term:22s} {w:+.3f}")




test_df = df_clean.loc[X_test.index].copy()
test_df["svm_score"] = model.decision_function(X_test)

top_true = test_df[test_df["for_devs"] == True].sort_values("svm_score", ascending=False).iloc[0]
top_false = test_df[test_df["for_devs"] == False].sort_values("svm_score", ascending=True).iloc[0]

print("=== MOST for_devs=True MESSAGE ===")
print(f"Row: {top_true.name} | act: {top_true['act']} | score: {top_true['svm_score']:+.3f}\n")
print(top_true["prompt"])

print("\n" + "=" * 50 + "\n")

print("=== MOST for_devs=False MESSAGE ===")
print(f"Row: {top_false.name} | act: {top_false['act']} | score: {top_false['svm_score']:+.3f}\n")
print(top_false["prompt"])





#MAKING SENTENCES ######################################################

X_train, X_test, y_train, y_test = train_test_split(
    df_clean["text"],
    df_clean["for_devs"].astype(int),
    test_size=0.2,
    random_state=42,
    stratify=df_clean["for_devs"].astype(int),
)

model = Pipeline(
    [
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=8000,
                sublinear_tf=True,
                stop_words="english",
            ),
        ),
        (
            "clf",
            LinearSVC(
                C=1.0, dual="auto", class_weight="balanced", random_state=42
            ),
        ),
    ]
)
model.fit(X_train, y_train)


# 2. Build a word-by-word transition table from prompts
def build_word_markov(prompts):
    transitions = defaultdict(list)
    starts = []

    for text in prompts.dropna():
        for raw_sent in re.split(r"[.!?\n]+", str(text)):
            words = re.findall(r"[a-zA-Z][a-zA-Z0-9'-]*", raw_sent.lower())
            if len(words) < 5:
                continue
            starts.append(words[0])
            for i in range(len(words) - 1):
                transitions[words[i]].append(words[i + 1])

    return transitions, starts


train_df = df_clean.loc[X_train.index]
dev_trans, dev_starts = build_word_markov(
    train_df[train_df["for_devs"] == True]["prompt"]
)
nondev_trans, nondev_starts = build_word_markov(
    train_df[train_df["for_devs"] == False]["prompt"]
)

rng = random.Random(42)


def generate_one_word_at_a_time(transitions, starts, min_words=5, max_words=10):
    current_word = rng.choice(starts)
    sentence_words = [current_word]

    while len(sentence_words) < max_words:
        next_options = transitions.get(current_word)
        if not next_options:
            break
        current_word = rng.choice(next_options)
        sentence_words.append(current_word)

        if len(sentence_words) >= min_words and rng.random() < 0.25:
            break

    sent = " ".join(sentence_words)
    return sent[0].upper() + sent[1:] + "."


def rank_generated(transitions, starts, want_dev=True, attempts=60, top_k=3):
    scored = []
    for _ in range(attempts):
        sent = generate_one_word_at_a_time(transitions, starts)
        score = float(model.decision_function([sent])[0])
        pred = bool(model.predict([sent])[0])
        scored.append((score, pred, sent))

    scored.sort(key=lambda item: item[0], reverse=want_dev)
    return scored[:top_k]


print("=== Word-by-word sentences from for_devs=True prompts ===")
for score, pred, sent in rank_generated(dev_trans, dev_starts, want_dev=True):
    print(f"  [{score:+.3f} | pred={pred}] {sent}")

print("\n=== Word-by-word sentences from for_devs=False prompts ===")
for score, pred, sent in rank_generated(
    nondev_trans, nondev_starts, want_dev=False
):
    print(f"  [{score:+.3f} | pred={pred}] {sent}")