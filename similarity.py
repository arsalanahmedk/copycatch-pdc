"""
Text similarity engine for CopyCatch.

Method (standard in plagiarism-detection research):
1. Clean each assignment and split it into words (tokenisation).
2. Remove common stop-words such as "the", "is" and "and".
3. Convert every assignment into a TF-IDF vector.  Words that appear
   in almost every assignment get a low weight; rare, meaningful
   words get a high weight.
4. Compare every pair with a hybrid score: TF-IDF cosine similarity,
   word containment (how much of the smaller assignment's vocabulary
   appears in the other) and bigram containment (copied phrases).
   1.0 means identical wording, 0.0 means no common meaningful words.
   A hybrid score is used because pure cosine under-scores lightly
   edited copies, while containment alone over-scores honest answers
   on the same topic.
"""

import math
import random
import re
from collections import Counter

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "when",
    "at", "by", "for", "with", "about", "into", "through", "after",
    "over", "between", "out", "against", "during", "without", "before",
    "under", "around", "among", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "shall", "should", "can", "could", "may", "might", "must",
    "of", "to", "in", "on", "as", "it", "its", "this", "that", "these",
    "those", "i", "we", "you", "he", "she", "they", "them", "his",
    "her", "their", "our", "your", "my", "me", "him", "us", "am",
    "also", "than", "so", "such", "because", "while", "where", "which",
    "who", "whom", "what", "how", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "no", "nor", "not", "only", "own",
    "same", "too", "very", "just", "from", "up", "down", "there",
    "here", "once", "again", "further", "therefore", "however",
    "moreover", "example", "result", "contrast", "overall", "clearly",
    "addition", "practice", "using", "used", "use", "based",
    "different", "important", "system", "systems",
}

WORD_RE = re.compile(r"[a-z0-9]+")
SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]?")
# Two-word phrases catch copied phrasing even when single common words
# (for example "parallel computing") appear in every assignment.
BIGRAM_WEIGHT = 1.6


def tokenize(text):
    """Lowercase words with stop-words and one-letter words removed."""
    return [
        word for word in WORD_RE.findall(text.lower())
        if word not in STOPWORDS and len(word) > 1
    ]


def features(tokens):
    """Word counts for the TF-IDF vector."""
    return Counter(tokens)


def build_profiles(texts):
    """Everything a worker needs to score pairs for these documents."""
    vectors = build_vectors(texts)
    profiles = []
    for text, vector in zip(texts, vectors):
        tokens = tokenize(text)
        profiles.append({
            "vector": vector,
            "words": set(tokens),
            "bigrams": set(zip(tokens, tokens[1:])),
            "word_count": max(len(text.split()), 1),
            "sentences": {part.strip().lower()
                          for part in SENTENCE_RE.findall(text)
                          if len(part.strip()) > 3},
        })
    return profiles


def pair_score(profile_a, profile_b):
    """Hybrid similarity of two documents, with its three parts."""
    cosine = cosine_similarity(profile_a["vector"], profile_b["vector"])
    words_a, words_b = profile_a["words"], profile_b["words"]
    containment = (
        len(words_a & words_b) / min(len(words_a), len(words_b))
        if words_a and words_b else 0.0
    )
    bigrams_a, bigrams_b = profile_a["bigrams"], profile_b["bigrams"]
    bigram_containment = (
        len(bigrams_a & bigrams_b) / min(len(bigrams_a), len(bigrams_b))
        if bigrams_a and bigrams_b else 0.0
    )
    final = 0.55 * containment + 0.25 * cosine + 0.20 * bigram_containment
    return {
        "similarity": round(final * 100, 2),
        "cosine_percent": round(cosine * 100, 2),
        "word_overlap_percent": round(containment * 100, 2),
        "phrase_overlap_percent": round(bigram_containment * 100, 2),
    }


def build_vectors(texts):
    """Return one L2-normalised TF-IDF vector (dict) per document."""
    documents = [features(tokenize(text)) for text in texts]
    total_docs = len(documents)

    document_frequency = Counter()
    for document in documents:
        for term in document:
            document_frequency[term] += 1

    vectors = []
    for document in documents:
        vector = {}
        for term, count in document.items():
            # Smoothed IDF: always positive, rare terms weigh more.
            idf = math.log((1 + total_docs) / (1 + document_frequency[term])) + 1
            vector[term] = (1 + math.log(count)) * idf if count > 0 else 0.0
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm > 0:
            vector = {term: value / norm for term, value in vector.items()}
        vectors.append(vector)
    return vectors


def cosine_similarity(vector_a, vector_b):
    """Cosine similarity of two normalised sparse vectors (0 to 1)."""
    if not vector_a or not vector_b:
        return 0.0
    # Iterate over the smaller vector: fewer lookups, same answer.
    if len(vector_a) > len(vector_b):
        vector_a, vector_b = vector_b, vector_a
    score = sum(
        weight * vector_b.get(term, 0.0)
        for term, weight in vector_a.items()
    )
    return max(0.0, min(1.0, score))


def all_pairs(count):
    """Every pair (i, j) with i < j.  For n documents: n(n-1)/2 pairs."""
    return [(i, j) for i in range(count) for j in range(i + 1, count)]


def split_chunks(items, chunk_size):
    return [
        items[start:start + chunk_size]
        for start in range(0, len(items), chunk_size)
    ]


def sentences(text):
    return [
        sentence.strip()
        for sentence in SENTENCE_RE.findall(text)
        if len(sentence.strip()) >= 25
    ]


def _sentence_words(sentence):
    return set(tokenize(sentence))


def common_sentences(text_a, text_b, limit=8):
    """Sentences in A that also appear (exactly or nearly) in B.

    This is the evidence a teacher sees: not just a percentage, but
    the actual copied lines.
    """
    sentences_b = sentences(text_b)
    words_b = [_sentence_words(sentence) for sentence in sentences_b]
    matches = []
    used = set()
    for sentence_a in sentences(text_a):
        words_a = _sentence_words(sentence_a)
        if len(words_a) < 4:
            continue
        best_index, best_score = None, 0.0
        for index, words in enumerate(words_b):
            if index in used or not words:
                continue
            union = words_a | words
            score = len(words_a & words) / len(union) if union else 0.0
            if score > best_score:
                best_index, best_score = index, score
        if best_index is not None and best_score >= 0.55:
            used.add(best_index)
            matches.append({
                "sentence_a": sentence_a,
                "sentence_b": sentences_b[best_index],
                "match_percent": round(best_score * 100, 1),
            })
            if len(matches) >= limit:
                break
    return matches


def common_terms(vector_a, vector_b, limit=12):
    """Most important shared terms, strongest first."""
    shared = [
        (term, min(weight, vector_b[term]))
        for term, weight in vector_a.items()
        if term in vector_b and " " not in term
    ]
    shared.sort(key=lambda item: item[1], reverse=True)
    return [term for term, _ in shared[:limit]]


# ----------------------------------------------------------------------
# Sample data: a small class where some students copied each other.
# Names are fictional.  The topic is the PDC course itself, so the
# teacher can see both honest similar answers and real copying.
# ----------------------------------------------------------------------
SAMPLE_ASSIGNMENTS = [
    ("Ali Raza", """Parallel computing divides a large problem into smaller parts that run at the same time on different processor cores. Each core works on its own part of the data, so the total time falls. The main difficulty is dividing the work fairly, because if one core receives more work than the others, the remaining cores wait idle. Programmers also have to combine the partial results carefully at the end. Weather forecasting, image processing and scientific simulation all use parallel computing because their data can be split into independent sections. In my view, the biggest benefit is speed, but the program becomes harder to write and test than a sequential program."""),
    ("Fatima Noor", """Parallel computing means dividing a large problem into smaller parts that run at the same time on different processor cores. Each core works on its own part of the data, so the total time becomes less. The main difficulty is dividing the work fairly, because if one core gets more work than the others, the remaining cores wait idle. Programmers also have to combine the partial results carefully at the end. Weather forecasting, image processing and scientific simulation all use parallel computing because their data can be divided into independent sections. In my opinion, the biggest benefit is speed, but the program becomes harder to write and test than a sequential program."""),
    ("Bilal Ahmed", """Distributed computing connects separate computers through a network so they can cooperate on one service or problem. Every computer has its own processor and memory, and the machines communicate by sending messages. The internet, cloud platforms and online banking systems are everyday examples. A distributed system can keep working when one machine fails, which makes it more reliable than a single computer. However, network delay, security and keeping data consistent on all machines are serious challenges. Designing such a system needs careful planning because a message can arrive late, twice, or not at all."""),
    ("Ayesha Khan", """A distributed system is a group of independent computers linked by a network that work together as one system. Each machine owns its processor and memory, and communication happens through message passing. Cloud services, the internet and banking networks all follow this model. If one computer stops, the others can continue the service, so reliability improves. The difficult parts are network delay, security risks and data consistency across machines. Because messages may be delayed or lost, the design must handle failures from the beginning instead of treating them as rare events."""),
    ("Usman Tariq", """OpenMP makes parallel programming easier in C and C++ because the programmer only adds compiler directives to existing code. A pragma before a loop tells the compiler to share the loop iterations among threads. Variables can be shared between threads or private to each thread, and a reduction clause safely combines values such as a total sum. The main risk is a race condition, where two threads update the same variable at the same time and the answer becomes wrong. Barriers and critical sections prevent this, although too much synchronisation removes the speed benefit."""),
    ("Hassan Javed", """MPI, the Message Passing Interface, is used when processes have separate memory and must exchange data explicitly. Every process receives a rank, and the total number of processes is called the size. A process sends data with MPI_Send and receives it with MPI_Recv, while collective operations such as broadcast and reduce involve all processes together. MPI programs can run on a cluster of many computers, so they scale to very large problems. The price is complexity: the programmer must decide exactly which process sends what, and a mismatch between send and receive can deadlock the whole program."""),
    ("Maryam Aslam", """A race condition happens when the result of a program depends on the unpredictable order in which threads run. For example, if two threads increase the same counter together, one update can be lost and the final value is smaller than expected. This bug is dangerous because the program may pass testing many times and fail only occasionally. Mutex locks, atomic operations and critical sections protect shared data by allowing only one thread at a time. Good parallel design reduces shared data in the first place, because every lock also slows the program down."""),
    ("Ahmed Sheikh", """Sockets allow two programs to communicate over a network using an IP address and a port number. In TCP communication, the server binds to a port, listens for connections and accepts a client. After the connection is established, both sides can send and receive messages in order. TCP is reliable because lost data is sent again automatically. A chat application is a simple example: the server receives a message from one client and forwards it to the others. The programmer must handle clients disconnecting suddenly, otherwise the server can crash."""),
    ("Zainab Fatima", """Remote Procedure Call, or RPC, lets a program call a function that actually runs on another computer. The client uses a stub, also called a proxy, which packs the function name and arguments into a message. This packing is called marshalling. The server stub unpacks the message, calls the real function and sends the result back. RPC hides the network details, so distributed code looks almost like normal local code. Python provides XML-RPC in its standard library, which makes it easy to build a small client and server for learning."""),
    ("Omar Farooq", """Speedup measures how much faster a parallel program is compared with the sequential version. It is calculated by dividing the sequential time by the parallel time. Amdahl's law explains why speedup has a limit: the part of the program that must run sequentially cannot be improved by adding processors. If ten percent of a program is sequential, the maximum speedup is ten, even with unlimited processors. Communication overhead also reduces real speedup, especially when the problem is small. Therefore, parallel computing helps most when the workload is large."""),
    ("Iqra Bibi", """Load balancing means distributing work so that every processor finishes at nearly the same time. If one processor receives a heavy part while others receive light parts, the whole program waits for the slowest processor. Static balancing divides work before the program starts, while dynamic balancing gives new work to whichever processor becomes free first. Dynamic balancing is better when tasks have unequal sizes, for example checking prime numbers in a range. Good load balancing is often the difference between a parallel program that is truly faster and one that only looks parallel."""),
    ("Hamza Iqbal", """Flynn's taxonomy classifies computer architectures by their instruction and data streams. SISD is the classic single processor machine. SIMD applies one instruction to many data items at the same time, which is how graphics processors and vector units work. MIMD allows different processors to execute different instructions on different data, and most modern multicore computers and clusters belong to this category. MISD is rare in practice. The taxonomy is old, but it still gives students a simple map for comparing architectures before studying real systems."""),
    ("Sara Malik", """RPC, which stands for Remote Procedure Call, allows a program to call a function that runs on another computer. A stub on the client side, also called a proxy, packs the function name and arguments into a message, and this packing is known as marshalling. On the server side, the stub unpacks the message, calls the real function and returns the result to the client. Because RPC hides the network details, distributed code looks almost like normal local code. For learning, Python's built-in XML-RPC makes it easy to build a small client and server."""),
    ("Daniyal Asif", """Cloud computing delivers computing services such as storage, servers and databases over the internet instead of owning physical hardware. Companies pay only for the resources they use, so a small startup can start with one server and grow later. The main service models are infrastructure, platform and software as a service. Cloud providers also handle backups and hardware maintenance. The risks are dependence on internet connectivity, monthly costs that can grow silently, and trusting another company with private data. Choosing a cloud service therefore needs both technical and financial judgement."""),
]


def sample_documents():
    return [
        {"name": name, "text": text}
        for name, text in SAMPLE_ASSIGNMENTS
    ]


# ----------------------------------------------------------------------
# Large synthetic class for the performance demo.  Deterministic, so
# every run gives the same documents and the same planted copies.
# ----------------------------------------------------------------------
_TOPIC_WORDS = {
    "parallel": "processor core thread parallel speedup workload division synchronisation barrier reduction shared memory iteration scheduling overhead performance scaling".split(),
    "distributed": "network message server client latency fault tolerance consistency replication cluster node communication protocol reliability availability partition".split(),
    "database": "table query index transaction record schema normalisation join constraint storage retrieval integrity backup recovery locking".split(),
    "networks": "packet routing switch bandwidth protocol layer address congestion throughput delay firewall gateway subnet transmission".split(),
    "security": "encryption password attack vulnerability authentication authorisation malware phishing firewall audit threat cipher access".split(),
    "ai": "model training dataset feature classification regression neural learning prediction accuracy validation inference algorithm".split(),
}
_CONNECTORS = (
    "therefore", "however", "moreover", "in practice", "for example",
    "as a result", "in contrast", "overall", "clearly", "in addition",
)


_WORD_PARTS = (
    "data system process network service model design method result "
    "value control access storage signal memory compute resource task "
    "layer protocol module engine pattern structure function"
).split()


def _topic_vocabulary(topic):
    """A wide vocabulary, so large documents have realistic unique words."""
    base = _TOPIC_WORDS[topic]
    vocabulary = list(base)
    for first in base:
        for second in _WORD_PARTS:
            vocabulary.append(f"{first}{second}")
    return vocabulary


def _synthetic_document(rng, topic):
    words = _topic_vocabulary(topic)
    # Each student writes with their own preferred vocabulary, like a
    # real class: same topic, but different wording.  Without this,
    # synthetic documents share so many words that honest work looks
    # copied.
    preferred = rng.sample(words, min(60, len(words)))
    sentences_out = []
    for _ in range(rng.randint(20, 28)):
        chosen = [
            rng.choice(preferred) if rng.random() < 0.90
            else rng.choice(words)
            for _ in range(rng.randint(9, 14))
        ]
        sentence = " ".join(chosen)
        sentences_out.append(
            f"{rng.choice(_CONNECTORS).capitalize()} {sentence}."
        )
    return " ".join(sentences_out)


def large_documents(count=200, seed=42):
    """`count` synthetic assignments; every 25th copies an earlier one."""
    if not 2 <= count <= 300:
        raise ValueError("count must be between 2 and 300")
    rng = random.Random(seed)
    topics = list(_TOPIC_WORDS)
    documents = []
    for index in range(count):
        if index >= 25 and index % 25 == 0:
            # Planted copy: an earlier assignment with a few word swaps.
            source = documents[index - 17]["text"]
            words = source.split()
            for position in range(0, len(words), 14):
                words[position] = rng.choice(_TOPIC_WORDS["parallel"])
            text = " ".join(words)
        else:
            text = _synthetic_document(rng, topics[index % len(topics)])
        documents.append({
            "name": f"Student {index + 1:03d}",
            "text": text,
        })
    return documents
