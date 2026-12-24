"""Accuracy evaluation on labelled datasets (ground truth known).

Sample class: 2 planted copies + 1 paraphrase among 14 assignments.
Large synthetic class: every 25th document (from index 25) is a planted
copy of document index-17. All other pairs are honest.
"""
import similarity

def all_scores(docs):
    profiles = similarity.build_profiles([d["text"] for d in docs])
    scores = {}
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            scores[(i, j)] = similarity.pair_score(profiles[i], profiles[j])["similarity"]
    return scores

def report(name, docs, positives, thresholds=(25, 40, 60)):
    scores = all_scores(docs)
    print(f"\n{name}: {len(docs)} docs, {len(scores)} pairs, "
          f"{len(positives)} true copied/paraphrased pairs")
    for t in thresholds:
        flagged = {p for p, s in scores.items() if s >= t}
        tp = len(flagged & positives); fp = len(flagged - positives)
        fn = len(positives - flagged)
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        print(f"  threshold {t}%: flagged={len(flagged)} TP={tp} FP={fp} FN={fn} "
              f"precision={precision:.1%} recall={recall:.1%} F1={f1:.3f}")
    top = sorted(scores.items(), key=lambda kv: -kv[1])[:5]
    print("  top pairs:", [(docs[i]["name"], docs[j]["name"], round(s, 1))
                           for (i, j), s in top])
    honest = [s for p, s in scores.items() if p not in positives]
    print(f"  highest honest pair: {max(honest):.2f}%  "
          f"average honest: {sum(honest)/len(honest):.2f}%")
    return scores

if __name__ == "__main__":
    docs = similarity.sample_documents()
    idx = {d["name"]: i for i, d in enumerate(docs)}
    def pair(a, b):
        i, j = sorted((idx[a], idx[b])); return (i, j)
    positives = {pair("Ali Raza", "Fatima Noor"),
                 pair("Zainab Fatima", "Sara Malik"),
                 pair("Bilal Ahmed", "Ayesha Khan")}
    report("Sample class (hand-written, labelled)", docs, positives)
    for count in (200, 300):
        docs = similarity.large_documents(count)
        positives = {(i - 17, i) for i in range(25, count) if i % 25 == 0}
        report(f"Large synthetic class ({count})", docs, positives)
