"""
Trained ML judge for CopyCatch.

A logistic-regression classifier trained on a labelled dataset of
assignment pairs: copied, paraphrased, honest same-topic and honest
different-topic. It learns how to weigh the similarity signals
(word overlap, TF-IDF cosine, phrase overlap, ...) instead of using
hand-picked weights, and outputs P(copied or paraphrased).

Pure standard library: training and inference run anywhere, including
inside MPI workers and the live demo. Run `python ml_judge.py` to
rebuild the dataset, retrain, and print test-set metrics.
"""
import json
import math
import random
import re
from pathlib import Path

import similarity

MODEL_PATH = Path(__file__).resolve().parent / "model.json"
FEATURES = ["cosine", "containment", "bigram", "jaccard",
            "length_ratio", "sentence_overlap"]

_SYNONYMS = {
    "important": "significant", "different": "distinct", "large": "big",
    "small": "minor", "fast": "quick", "slow": "gradual", "main": "primary",
    "result": "outcome", "method": "approach", "process": "procedure",
    "system": "platform", "data": "information", "task": "job",
    "work": "effort", "time": "period", "part": "section",
    "shows": "demonstrates", "helps": "supports", "allows": "enables",
    "needs": "requires", "uses": "applies", "makes": "creates",
}

# ---------------------------------------------------------------- dataset
def _sentences(text):
    return [s.strip() for s in similarity.SENTENCE_RE.findall(text) if len(s.strip()) > 3]

def _light_copy(text, rng):
    words = text.split()
    for i in range(len(words)):
        if rng.random() < 0.06:
            words[i] = rng.choice(["system", "process", "method", "result", "data"])
    return " ".join(words)

def _paraphrase(text, rng):
    out = []
    for sentence in _sentences(text):
        words = []
        for word in sentence.split():
            clean = word.lower().strip(".,")
            if clean in _SYNONYMS and rng.random() < 0.8:
                words.append(_SYNONYMS[clean])
            elif rng.random() < rng.choice([0.18, 0.3, 0.42]):
                continue  # drop words, like a student rewriting
            else:
                words.append(word)
        if len(words) > 4:
            out.append(" ".join(words))
    rng.shuffle(out)
    return ". ".join(out) + "."

def build_dataset(seed=7, per_class=700):
    """Labelled pairs: 1 = copied/paraphrased, 0 = honest."""
    rng = random.Random(seed)
    topics = list(similarity._TOPIC_WORDS)
    sample_texts = [d["text"] for d in similarity.sample_documents()]
    pairs = []

    def base_doc():
        if rng.random() < 0.5:
            return rng.choice(sample_texts)
        return similarity._synthetic_document(rng, rng.choice(topics))

    for _ in range(per_class // 2):          # copied (sometimes partial)
        doc = base_doc()
        copied = _light_copy(doc, rng)
        if rng.random() < 0.4:  # copied half, wrote the rest themselves
            other = base_doc()
            sents = _sentences(copied)
            copied = " ".join(sents[:len(sents)//2]) + " " + \
                " ".join(_sentences(other)[len(_sentences(other))//2:])
        pairs.append((doc, copied, 1, "copied"))
    for _ in range(per_class // 2):          # paraphrased
        doc = base_doc()
        pairs.append((doc, _paraphrase(doc, rng), 1, "paraphrased"))
    for _ in range(per_class // 2):          # honest, same topic (hard)
        topic = rng.choice(topics)
        a = similarity._synthetic_document(rng, topic)
        b = similarity._synthetic_document(rng, topic)
        pairs.append((a, b, 0, "honest_same_topic"))
    for _ in range(per_class // 2):          # honest, different topic
        a = similarity._synthetic_document(rng, rng.choice(topics))
        b = similarity._synthetic_document(rng, rng.choice(topics))
        pairs.append((a, b, 0, "honest_diff_topic"))
    rng.shuffle(pairs)
    return pairs

# ---------------------------------------------------------------- features
def pair_features(text_a, text_b, profile_a=None, profile_b=None):
    if profile_a is None or profile_b is None:
        profile_a, profile_b = similarity.build_profiles([text_a, text_b])
    score = similarity.pair_score(profile_a, profile_b)
    words_a, words_b = profile_a["words"], profile_b["words"]
    jaccard = (len(words_a & words_b) / len(words_a | words_b)
               if words_a and words_b else 0.0)
    len_a = profile_a.get("word_count", max(len(text_a.split()), 1))
    len_b = profile_b.get("word_count", max(len(text_b.split()), 1))
    sents_a = profile_a.get("sentences") or {s.lower() for s in _sentences(text_a)}
    sents_b = profile_b.get("sentences") or {s.lower() for s in _sentences(text_b)}
    sentence_overlap = (len(sents_a & sents_b) / min(len(sents_a), len(sents_b))
                        if sents_a and sents_b else 0.0)
    return [
        score["cosine_percent"] / 100,
        score["word_overlap_percent"] / 100,
        score["phrase_overlap_percent"] / 100,
        jaccard,
        min(len_a, len_b) / max(len_a, len_b),
        sentence_overlap,
    ]

# ---------------------------------------------------------------- model
def _sigmoid(z):
    return 1 / (1 + math.exp(-max(-30, min(30, z))))

def train(pairs, epochs=600, lr=0.5, l2=0.001):
    X = [pair_features(a, b) for a, b, _, _ in pairs]
    y = [label for _, _, label, _ in pairs]
    n, d = len(X), len(FEATURES)
    mean = [sum(row[j] for row in X) / n for j in range(d)]
    std = [math.sqrt(sum((row[j] - mean[j]) ** 2 for row in X) / n) or 1.0
           for j in range(d)]
    Z = [[(row[j] - mean[j]) / std[j] for j in range(d)] for row in X]
    w, b = [0.0] * d, 0.0
    for _ in range(epochs):
        gw, gb = [0.0] * d, 0.0
        for row, label in zip(Z, y):
            p = _sigmoid(sum(wj * xj for wj, xj in zip(w, row)) + b)
            err = p - label
            for j in range(d):
                gw[j] += err * row[j]
            gb += err
        for j in range(d):
            w[j] -= lr * (gw[j] / n + l2 * w[j])
        b -= lr * gb / n
    return {"features": FEATURES, "mean": mean, "std": std,
            "weights": w, "bias": b}

def predict_proba(model, features):
    z = model["bias"] + sum(
        w * (x - m) / s
        for w, x, m, s in zip(model["weights"], features,
                              model["mean"], model["std"]))
    return _sigmoid(z)

def metrics(model, pairs, threshold=0.5):
    tp = fp = fn = tn = 0
    per_kind = {}
    for a, b, label, kind in pairs:
        pred = 1 if predict_proba(model, pair_features(a, b)) >= threshold else 0
        per_kind.setdefault(kind, [0, 0])
        per_kind[kind][1] += 1
        if pred == label:
            per_kind[kind][0] += 1
        if pred == 1 and label == 1: tp += 1
        elif pred == 1 and label == 0: fp += 1
        elif pred == 0 and label == 1: fn += 1
        else: tn += 1
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"accuracy": (tp + tn) / total, "precision": precision,
            "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn,
            "tn": tn, "per_kind": per_kind}

def load_model():
    if MODEL_PATH.exists():
        return json.loads(MODEL_PATH.read_text())
    return None

def judge(model, text_a, text_b, profile_a=None, profile_b=None):
    """P(copied or paraphrased) as a percentage, or None without a model."""
    if not model:
        return None
    feats = pair_features(text_a, text_b, profile_a, profile_b)
    return round(predict_proba(model, feats) * 100, 1)

if __name__ == "__main__":
    pairs = build_dataset()
    split = int(len(pairs) * 0.8)
    train_pairs, test_pairs = pairs[:split], pairs[split:]
    print(f"Dataset: {len(pairs)} labelled pairs "
          f"({sum(p[2] for p in pairs)} copied/paraphrased, "
          f"{sum(1 - p[2] for p in pairs)} honest)")
    print(f"Train: {len(train_pairs)}  Test (unseen): {len(test_pairs)}")
    model = train(train_pairs)
    for name, data in (("Train", train_pairs), ("TEST", test_pairs)):
        m = metrics(model, data)
        print(f"\n{name}: accuracy={m['accuracy']:.1%} precision={m['precision']:.1%} "
              f"recall={m['recall']:.1%} F1={m['f1']:.3f} "
              f"(TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']})")
        for kind, (correct, total) in sorted(m["per_kind"].items()):
            print(f"  {kind}: {correct}/{total} correct ({correct/total:.1%})")
    # Retrain on everything for the shipped model, keep test metrics honest.
    final = train(pairs)
    final["test_metrics"] = {k: v for k, v in metrics(model, test_pairs).items()
                             if k != "per_kind"}
    final["dataset_size"] = len(pairs)
    MODEL_PATH.write_text(json.dumps(final, indent=2))
    print(f"\nSaved trained model to {MODEL_PATH.name} "
          f"(retrained on all {len(pairs)} pairs)")
    print("Weights:", {f: round(w, 3) for f, w in
                       zip(FEATURES, final["weights"])})
