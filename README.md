# CopyCatch — Distributed Assignment Similarity Checker

**Course:** Parallel & Distributed Computing (COMP-460 / COMP-460L)
**Student:** Arsalan Ahmed — B23F0001AI019
**Program:** BS Artificial Intelligence, PAF-IAST

**Live demo:** https://copycatch-pdc.vercel.app

## The problem

A teacher who wants to find copied assignments must compare every
student's work with every other student's work. For 50 students that
is 50 × 49 / 2 = **1,225 pairs**. For 200 students it is **19,900
pairs**. Nobody can read all of those by hand, so copying — especially
lightly edited copying — goes unnoticed. Commercial similarity tools
are also expensive and send student work to outside servers.

## The solution

CopyCatch is a complete web application that runs on the teacher's own
computer:

1. The teacher adds assignments in the **web frontend** — drag & drop
   `.txt` files, paste text, or load the built-in sample classes.
2. The server (MPI rank 0) cleans the text, removes stop-words and
   builds a **TF-IDF profile** for every assignment.
3. All pairs are divided into small chunks and sent to **MPI worker
   processes**, which score their pairs in parallel.
4. Workers return partial results; the server collects them with
   `MPI.ANY_SOURCE` / `MPI.ANY_TAG` and `MPI.Status`, giving the next
   chunk to whichever worker finishes first (**dynamic load
   balancing**).
5. The frontend shows flagged pairs with risk bands, a similarity
   heatmap, a distribution chart, students needing attention, worker
   statistics, measured speedup, and — most importantly — the
   **actual common sentences as evidence** for every flagged pair.

Similarity is a hybrid score used in plagiarism-detection research:
55% word containment + 25% TF-IDF cosine similarity + 20% phrase
(bigram) containment. Pure cosine under-scores lightly edited copies;
containment alone over-scores honest answers on the same topic.

## How to run

Install MPI once:

- **Windows:** install Microsoft MPI, then `pip install mpi4py`
- **Linux / WSL:** `sudo apt install openmpi-bin libopenmpi-dev`, then `pip install mpi4py`
- **Google Colab:** `!apt-get -qq install -y openmpi-bin libopenmpi-dev` and `!pip install -q mpi4py`
  (the same commands used in Lab 09)

Start the server with 4 processes (1 web server + 3 workers):

```
mpiexec -n 4 python app.py
```

Then open **http://127.0.0.1:8000** in your browser, click
**Load sample class (14)**, then **Run Analysis**.

Without MPI it still runs in a clearly labelled single-process demo
mode:

```
python app.py
```

## Demo guide (for presentation day)

1. **Load sample class (14)** → **Run Analysis**. Two copied pairs are
   flagged High (88.5% and 81.2%), one paraphrased pair is flagged
   Review (30.2%), and every honest pair stays below 19%.
2. Click **Evidence** on the top pair: the copied sentences are shown
   side by side with match percentages.
3. **Load large class (200)** → **Run Analysis**. Now 19,900 pairs are
   compared by the MPI workers and the speedup against the sequential
   version is measured live.
4. Download the results as CSV or JSON from the Results section.

## Verified results (24 Dec 2026, real MPI run)

| Test | Result |
|---|---|
| Sample class, 14 assignments, 91 pairs | 3 flagged: 88.5% and 81.2% (High), 30.2% (Review); highest honest pair 18.7% |
| Large class, 200 assignments, 19,900 pairs | Planted copies found at 94–96% similarity; parallel faster than sequential (about 1.2–1.5× on a shared-CPU test VM) |
| Large class, 300 assignments, 44,850 pairs | Completed with 3 workers, about 1.7× speedup on the same VM |
| Automatic tests | 12 tests pass (`python -m unittest test_project -v`) |
| Frontend | Render-checked in a real browser (desktop + mobile), no console errors |

Exact times and speedup vary by machine; on a normal laptop with
4+ free cores the parallel advantage is larger. For a tiny class the
MPI communication overhead is bigger than the calculation, and the
frontend says so honestly instead of showing a fake speedup.

## Files

| File | Purpose |
|---|---|
| `app.py` | Web server (rank 0), JSON API, MPI workers, job manager |
| `similarity.py` | TF-IDF profiles, hybrid similarity, evidence, sample data |
| `static/index.html` / `styles.css` / `app.js` | Proper web frontend (dashboard, results, heatmap, evidence modal) |
| `test_project.py` | 12 automatic tests |
| `CopyCatch_Report.docx` / `.pdf` | Project report |
| `CopyCatch_Presentation.pptx` | Presentation |
| `architecture_diagram.png` | System architecture diagram |
| `screenshot_*.png` | Frontend screenshots from the verified run |
| `VIVA_NOTES.md` | Simple viva questions and answers |

## PDC concepts used

| Concept | Where |
|---|---|
| Client-server / distributed service (Labs 05–07) | Browser frontend talks to the rank-0 server over HTTP/JSON |
| MPI rank and size (Lab 09) | Rank 0 = web server, ranks 1+ = similarity workers |
| Sending part of the data (Lab 11) | Pair chunks are sliced and sent to workers; profiles are sent once, not with every pair |
| `ANY_SOURCE` / `ANY_TAG` / `MPI.Status` (Lab 11) | Server collects partial results from whichever worker finishes first |
| Data parallelism | Every worker scores different pairs of the same class |
| Dynamic load balancing | A free worker immediately receives the next chunk |
| Speedup / Amdahl's law | Sequential comparison built into every analysis |
| Communication overhead | Honestly shown: tiny classes do not benefit from MPI |

## Honest limitations

- Similarity is **evidence for teacher review, not proof of cheating**.
  Honest answers on the same topic share words, and a fully rewritten
  copy can score low. The judgement stays human.
- It compares students **within the class** (intra-corpal). It does
  not search the internet or compare against books.
- Text assignments only (`.txt` / pasted text). PDF/DOCX extraction
  and code-assignment checking are future work.
- No login: it is designed to run locally on the teacher's computer,
  which also means student work never leaves that computer.
- If a worker process crashes, the current job fails with an error
  message instead of hanging; automatic chunk reassignment is
  future work.

## Run it

MPI parallel mode (the real PDC demo):

```bash
pip install mpi4py   # plus OpenMPI (Linux) or MS-MPI (Windows)
mpiexec -n 4 python app.py
# open http://127.0.0.1:8000
```

Without MPI it still runs in clearly labelled single-process mode:

```bash
python app.py
```

## Deploy it

- **Vercel:** import this repository — `vercel.json` + `api/index.py`
  serve the same frontend and API in single-process mode.
- **Render:** `render.yaml` is included (free web service,
  `python app.py --host 0.0.0.0`).

The live deployment is a demo of the frontend/API; true MPI parallel
execution runs on your own machine with the command above.

## Tests

```bash
python -m unittest test_project -v   # 15 tests
```

## Accuracy (labelled datasets, `python evaluate_accuracy.py`)

| Dataset | Threshold | Precision | Recall |
|---|---|---|---|
| Sample class, 14 docs, 3 true pairs | 25% | 100% | 100% |
| Large synthetic, 200 docs, 7 planted copies | 40% / 60% | 100% | 100% |
| Large synthetic, 300 docs, 11 planted copies | 40% / 60% | 100% | 100% |

At the 25% Review threshold recall stays 100% but same-topic honest
pairs also enter the review list (highest honest pair 32–33% in the
synthetic class, 18.7% in the sample class) — that band means
"teacher, look at this", not "copied". Similarity is evidence for
review, never automatic proof of cheating.

## Security

- Security headers on every response: CSP, `X-Frame-Options: DENY`,
  `nosniff`, no-referrer, permissions policy, COOP; HSTS on Vercel.
- Per-IP rate limits (10 analyses/min, 240 API calls/min).
- Input limits: max 300 documents, 60,000 chars each, 8 MB body.
- Path-traversal guard on static files; all user text HTML-escaped
  in the frontend (XSS-safe); no accounts, no stored student data —
  jobs live in memory only and are discarded.

## Trained ML judge (`ml_judge.py`, `model.json`)

CopyCatch also carries a trained logistic-regression judge. It was
trained on a labelled dataset of **1,400 assignment pairs** (copied,
paraphrased, honest same-topic, honest different-topic), learning how
to weigh six signals: TF-IDF cosine, word containment, phrase
overlap, Jaccard, length ratio and sentence overlap.

Held-out test set (280 unseen pairs): **accuracy 100%, precision
100%, recall 100%** on that dataset. On the hand-written sample
class the judge scores the two planted copies 100% and 99.7%, and
keeps every honest pair below 4%. Honest limit: a heavily rewritten
paraphrase (the sample class contains one at 30.2% similarity) scores
low with the judge too — that is why the Review band and the
sentence evidence stay in the product. Retrain any time with
`python ml_judge.py`.
