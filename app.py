"""
CopyCatch - Distributed Assignment Similarity Checker
------------------------------------------------------
Parallel & Distributed Computing (COMP-460 / COMP-460L)

The problem
-----------
A teacher with 50 students must compare every assignment with every
other assignment to find copying: 50 x 49 / 2 = 1,225 pairs.  With
200 students it is 19,900 pairs.  Nobody can read all of those by
hand, so copying goes unnoticed.

The solution
------------
* A proper web frontend (static/) where the teacher adds assignments.
* This server (MPI rank 0) builds TF-IDF profiles and divides the
  pairs of assignments among MPI worker processes.
* Workers score their pairs in parallel and return partial results.
  The server collects them with MPI.ANY_SOURCE / MPI.ANY_TAG and
  MPI.Status (Lab 11), using dynamic load balancing: a worker that
  finishes a chunk immediately receives the next chunk.
* The frontend shows flagged pairs, a similarity heatmap, the actual
  copied sentences as evidence, and the measured speedup.

Run with MPI (1 server + 3 workers):
    mpiexec -n 4 python app.py
    then open http://127.0.0.1:8000

Run without MPI (single-process demo mode, still fully works):
    python app.py
"""

import argparse
import os
import json
import math
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import similarity
import ml_judge

JUDGE_MODEL = ml_judge.load_model()

try:
    from mpi4py import MPI
except (ImportError, RuntimeError, OSError):
    # mpi4py missing, or installed without an MPI runtime.
    MPI = None

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TASK_TAG = 1
RESULT_TAG = 2
MAX_DOCUMENTS = 300
MAX_TEXT_CHARS = 60_000
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_KEPT_JOBS = 10

# Security headers sent on every response (local server + live demo).
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; "
        "form-action 'self'"),
}

# Simple per-IP rate limits (requests per minute) for the public demo.
RATE_LIMITS = {"analyze": 10, "api": 240}
_rate_buckets = {}
_rate_lock = threading.Lock()

def rate_limited(bucket, client_ip, limit=None, now=None):
    """True when this IP exceeded the bucket's per-minute limit."""
    import time as _time
    now = _time.time() if now is None else now
    limit = RATE_LIMITS[bucket] if limit is None else limit
    key = (bucket, client_ip)
    with _rate_lock:
        hits = [t for t in _rate_buckets.get(key, []) if now - t < 60]
        if len(hits) >= limit:
            _rate_buckets[key] = hits
            return True
        hits.append(now)
        _rate_buckets[key] = hits
        return False


# ----------------------------------------------------------------------
# MPI worker (rank 1, 2, 3, ...)
# ----------------------------------------------------------------------
def worker_loop(comm):
    rank = comm.Get_rank()
    profiles = None
    while True:
        task = comm.recv(source=0, tag=TASK_TAG)
        if task["type"] == "stop":
            break
        started = time.perf_counter()
        if task["type"] == "load_profiles":
            # Documents are sent once per job, not once per pair.
            # Sending the full text with every pair would waste far
            # more time on communication than on calculation.
            profiles = task["profiles"]
            result = {"type": "loaded", "documents": len(profiles)}
        elif task["type"] == "pairs":
            if profiles is None:
                result = {"type": "error",
                          "error": "Worker received pairs before profiles."}
            else:
                result = {
                    "type": "pairs",
                    "results": [
                        {"i": i, "j": j,
                         **similarity.pair_score(profiles[i], profiles[j]),
                         "judge_percent": ml_judge.judge(
                             JUDGE_MODEL, "", "", profiles[i], profiles[j])}
                        for i, j in task["pairs"]
                    ],
                }
        else:
            result = {"type": "error",
                      "error": f"Unknown task type: {task['type']}"}
        result["worker_rank"] = rank
        result["seconds"] = round(time.perf_counter() - started, 6)
        comm.send(result, dest=0, tag=RESULT_TAG)


# ----------------------------------------------------------------------
# Analysis job (runs on rank 0, in its own thread)
# ----------------------------------------------------------------------
class JobManager:
    def __init__(self, comm=None):
        self.comm = comm
        self.size = comm.Get_size() if comm is not None else 1
        self.workers = list(range(1, self.size))
        self.jobs = {}
        self.lock = threading.Lock()
        self.active_job_id = None

    def status(self):
        return {
            "mode": "MPI" if self.workers else "single-process demo",
            "total_processes": self.size,
            "worker_processes": len(self.workers),
            "worker_ranks": self.workers,
            "busy": self.active_job_id is not None,
        }

    def start_job(self, documents, threshold, compare_sequential):
        with self.lock:
            if self.active_job_id is not None:
                return None
            job_id = uuid.uuid4().hex[:12]
            self.jobs[job_id] = {
                "job_id": job_id,
                "status": "running",
                "stage": "Preparing documents",
                "progress_percent": 0,
                "documents": documents,
                "threshold": threshold,
                "created_at": time.strftime("%H:%M:%S"),
                "result": None,
                "error": None,
            }
            self.active_job_id = job_id
            # Keep only the most recent jobs so memory cannot grow forever.
            while len(self.jobs) > MAX_KEPT_JOBS:
                oldest = next(iter(self.jobs))
                if oldest == job_id:
                    break
                del self.jobs[oldest]
        thread = threading.Thread(
            target=self._run_job,
            args=(job_id, documents, threshold, compare_sequential),
            daemon=True,
        )
        thread.start()
        return job_id

    def _set_progress(self, job_id, stage, percent):
        job = self.jobs.get(job_id)
        if job is not None:
            job["stage"] = stage
            job["progress_percent"] = max(0, min(100, round(percent)))

    def _run_job(self, job_id, documents, threshold, compare_sequential):
        try:
            result = self._analyse(
                job_id, documents, threshold, compare_sequential)
            job = self.jobs[job_id]
            job["result"] = result
            job["status"] = "done"
            job["stage"] = "Finished"
            job["progress_percent"] = 100
        except Exception as error:  # report, never hang the frontend
            job = self.jobs.get(job_id)
            if job is not None:
                job["status"] = "error"
                job["error"] = f"{type(error).__name__}: {error}"
        finally:
            with self.lock:
                if self.active_job_id == job_id:
                    self.active_job_id = None

    def _analyse(self, job_id, documents, threshold, compare_sequential):
        texts = [document["text"] for document in documents]
        self._set_progress(job_id, "Building TF-IDF profiles", 5)
        profiles = similarity.build_profiles(texts)
        pairs = similarity.all_pairs(len(documents))
        total_pairs = len(pairs)

        started = time.perf_counter()
        worker_stats = {}
        pair_results = []

        if self.workers:
            self._set_progress(
                job_id, "Sending profiles to MPI workers", 10)
            for worker in self.workers:
                self.comm.send(
                    {"type": "load_profiles", "profiles": profiles},
                    dest=worker, tag=TASK_TAG,
                )
            for _ in self.workers:
                status = MPI.Status()
                ack = self.comm.recv(
                    source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
                if ack.get("type") != "loaded":
                    raise RuntimeError(
                        f"Worker {status.Get_source()} failed to load "
                        f"profiles: {ack.get('error', ack)}")

            # Dynamic load balancing: many small chunks, and whichever
            # worker replies first immediately gets the next chunk.
            chunk_size = max(
                5, math.ceil(total_pairs / (len(self.workers) * 6)))
            queue = similarity.split_chunks(pairs, chunk_size)
            completed = 0
            active = 0
            for worker in self.workers:
                if queue:
                    self.comm.send(
                        {"type": "pairs", "pairs": queue.pop(0)},
                        dest=worker, tag=TASK_TAG,
                    )
                    active += 1
            while active:
                status = MPI.Status()
                reply = self.comm.recv(
                    source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
                if reply.get("type") != "pairs":
                    raise RuntimeError(
                        f"Worker {status.Get_source()} error: "
                        f"{reply.get('error', reply)}")
                results = reply["results"]
                pair_results.extend(results)
                completed += len(results)
                stats = worker_stats.setdefault(
                    reply["worker_rank"],
                    {"worker_rank": reply["worker_rank"], "chunks": 0,
                     "pairs": 0, "seconds": 0.0})
                stats["chunks"] += 1
                stats["pairs"] += len(results)
                stats["seconds"] = round(
                    stats["seconds"] + reply["seconds"], 6)
                active -= 1
                self._set_progress(
                    job_id,
                    f"Comparing assignments ({completed} of {total_pairs} pairs)",
                    10 + 80 * completed / total_pairs,
                )
                if queue:
                    self.comm.send(
                        {"type": "pairs", "pairs": queue.pop(0)},
                        dest=status.Get_source(), tag=TASK_TAG,
                    )
                    active += 1
        else:
            self._set_progress(job_id, "Comparing assignments", 10)
            for index, (i, j) in enumerate(pairs):
                pair_results.append({
                    "i": i, "j": j,
                    **similarity.pair_score(profiles[i], profiles[j]),
                    "judge_percent": ml_judge.judge(
                        JUDGE_MODEL, "", "", profiles[i], profiles[j]),
                })
                if index % 200 == 0:
                    self._set_progress(
                        job_id,
                        f"Comparing assignments ({index} of {total_pairs} pairs)",
                        10 + 80 * index / total_pairs,
                    )
            worker_stats[0] = {
                "worker_rank": 0, "chunks": 1, "pairs": total_pairs,
                "seconds": round(time.perf_counter() - started, 6),
            }

        parallel_seconds = time.perf_counter() - started

        sequential_seconds = None
        speedup = None
        if compare_sequential:
            self._set_progress(
                job_id, "Running sequential version for speedup", 92)
            seq_started = time.perf_counter()
            for i, j in pairs:
                similarity.pair_score(profiles[i], profiles[j])
            sequential_seconds = time.perf_counter() - seq_started
            if self.workers and parallel_seconds > 0:
                speedup = round(sequential_seconds / parallel_seconds, 2)

        self._set_progress(job_id, "Preparing results", 97)
        pair_results.sort(key=lambda item: item["similarity"], reverse=True)
        for item in pair_results:
            item["name_a"] = documents[item["i"]]["name"]
            item["name_b"] = documents[item["j"]]["name"]
            item["risk"] = risk_band(item["similarity"])

        flagged = [
            item for item in pair_results
            if item["similarity"] >= threshold
        ]
        buckets = [0, 0, 0, 0, 0]  # 0-20, 20-40, 40-60, 60-80, 80-100
        for item in pair_results:
            buckets[min(4, int(item["similarity"] // 20))] += 1

        # One pass over the pairs, not one pass per student: with
        # 300 students that is the difference between 44,850 checks
        # and more than 13 million.
        highest = [0.0] * len(documents)
        flagged_per_student = [0] * len(documents)
        for item in pair_results:
            for index in (item["i"], item["j"]):
                if item["similarity"] > highest[index]:
                    highest[index] = item["similarity"]
                if item["similarity"] >= threshold:
                    flagged_per_student[index] += 1
        students = [
            {
                "index": index,
                "name": document["name"],
                "words": len(document["text"].split()),
                "highest_similarity": highest[index],
                "flagged_pairs": flagged_per_student[index],
            }
            for index, document in enumerate(documents)
        ]
        students.sort(
            key=lambda item: item["highest_similarity"], reverse=True)

        # Heatmap data only for a class-size result; a 300x300 matrix
        # would make the response huge and unreadable.
        matrix = None
        if len(documents) <= 30:
            matrix = [[100.0] * len(documents)
                      for _ in range(len(documents))]
            for item in pair_results:
                matrix[item["i"]][item["j"]] = item["similarity"]
                matrix[item["j"]][item["i"]] = item["similarity"]

        return {
            "execution_mode": "MPI" if self.workers else "single-process demo",
            "documents": len(documents),
            "comparisons": total_pairs,
            "threshold": threshold,
            "flagged_count": len(flagged),
            "highest_similarity": (
                pair_results[0]["similarity"] if pair_results else 0),
            "average_similarity": round(
                sum(item["similarity"] for item in pair_results)
                / total_pairs, 2) if total_pairs else 0,
            "parallel_seconds": round(parallel_seconds, 4),
            "sequential_seconds": (
                round(sequential_seconds, 4)
                if sequential_seconds is not None else None),
            "speedup": speedup,
            "workers_used": len(self.workers) if self.workers else 1,
            "worker_stats": sorted(
                worker_stats.values(), key=lambda item: item["worker_rank"]),
            "distribution": buckets,
            "flagged": flagged[:100],
            "top_pairs": pair_results[:100],
            "students": students,
            "matrix": matrix,
            "names": [document["name"] for document in documents],
        }

    def pair_detail(self, job_id, i, j):
        job = self.jobs.get(job_id)
        if job is None or job["status"] != "done":
            return None
        documents = job["documents"]
        if not (0 <= i < len(documents) and 0 <= j < len(documents)) or i == j:
            return None
        # Build profiles for the whole class, not just this pair:
        # TF-IDF weights depend on the full set, and the evidence
        # score must match the score shown in the results table.
        profiles = similarity.build_profiles(
            [document["text"] for document in documents])
        score = similarity.pair_score(profiles[i], profiles[j])
        return {
            "name_a": documents[i]["name"],
            "name_b": documents[j]["name"],
            "text_a": documents[i]["text"],
            "text_b": documents[j]["text"],
            **score,
            "judge_percent": ml_judge.judge(
                JUDGE_MODEL, "", "", profiles[i], profiles[j]),
            "risk": risk_band(score["similarity"]),
            "common_sentences": similarity.common_sentences(
                documents[i]["text"], documents[j]["text"]),
            "common_terms": similarity.common_terms(
                profiles[i]["vector"], profiles[j]["vector"]),
        }

    def history(self):
        items = []
        for job in reversed(list(self.jobs.values())):
            result = job["result"] or {}
            items.append({
                "job_id": job["job_id"],
                "time": job["created_at"],
                "status": job["status"],
                "documents": len(job["documents"]),
                "comparisons": result.get("comparisons"),
                "flagged_count": result.get("flagged_count"),
                "parallel_seconds": result.get("parallel_seconds"),
                "speedup": result.get("speedup"),
            })
        return items


def risk_band(score):
    if score >= 60:
        return "High"
    if score >= 40:
        return "Medium"
    if score >= 25:
        return "Review"
    return "Normal"


def validate_documents(payload):
    """Return (documents, threshold, compare) or raise ValueError."""
    if not isinstance(payload, dict):
        raise ValueError("Request must be a JSON object.")
    documents = payload.get("documents")
    if not isinstance(documents, list) or len(documents) < 2:
        raise ValueError("Add at least 2 assignments to compare.")
    if len(documents) > MAX_DOCUMENTS:
        raise ValueError(f"Maximum {MAX_DOCUMENTS} assignments per analysis.")

    cleaned = []
    seen_names = {}
    for position, document in enumerate(documents, start=1):
        if not isinstance(document, dict):
            raise ValueError(f"Assignment {position} is not valid.")
        name = str(document.get("name", "")).strip() or f"Student {position}"
        text = document.get("text")
        if not isinstance(text, str) or len(text.strip()) < 20:
            raise ValueError(
                f"'{name}' is too short. Each assignment needs at least "
                "20 characters of text.")
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError(
                f"'{name}' is too long. Maximum {MAX_TEXT_CHARS} "
                "characters per assignment.")
        # Duplicate names would confuse the report; make them unique.
        if name in seen_names:
            seen_names[name] += 1
            name = f"{name} ({seen_names[name]})"
        else:
            seen_names[name] = 1
        cleaned.append({"name": name[:80], "text": text.strip()})

    threshold = payload.get("threshold", 25)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("Threshold must be a number between 0 and 100.")
    if not 0 <= threshold <= 100:
        raise ValueError("Threshold must be between 0 and 100.")
    compare = bool(payload.get("compare_sequential", False))
    return cleaned, float(threshold), compare


# ----------------------------------------------------------------------
# HTTP server + JSON API
# ----------------------------------------------------------------------
def make_handler(manager):
    class Handler(BaseHTTPRequestHandler):
        server_version = "CopyCatch/1.0"

        def log_message(self, *args):
            pass  # keep the terminal clean for the demo

        def _send_json(self, data, status=200):
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for name, value in SECURITY_HEADERS.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path):
            content_types = {
                ".html": "text/html; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".js": "application/javascript; charset=utf-8",
                ".png": "image/png",
            }
            body = path.read_bytes()
            self.send_response(200)
            self.send_header(
                "Content-Type",
                content_types.get(path.suffix, "application/octet-stream"))
            self.send_header("Content-Length", str(len(body)))
            for name, value in SECURITY_HEADERS.items():
                self.send_header(name, value)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/api/") and rate_limited(
                    "api", self.client_address[0]):
                self._send_json({"error": "Too many requests. Wait a minute."}, 429)
                return
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            try:
                if path in ("/", "/index.html"):
                    self._send_file(STATIC_DIR / "index.html")
                elif path.startswith("/static/"):
                    requested = (STATIC_DIR / path[len("/static/"):]).resolve()
                    if STATIC_DIR.resolve() not in requested.parents \
                            or not requested.is_file():
                        self._send_json({"error": "File not found."}, 404)
                    else:
                        self._send_file(requested)
                elif path == "/api/status":
                    self._send_json(manager.status())
                elif path == "/api/sample":
                    self._send_json(
                        {"documents": similarity.sample_documents()})
                elif path == "/api/large-sample":
                    count = int(query.get("count", ["200"])[0])
                    self._send_json(
                        {"documents": similarity.large_documents(count)})
                elif path == "/api/history":
                    self._send_json({"history": manager.history()})
                elif path.startswith("/api/jobs/") and path.endswith("/pair"):
                    job_id = path.split("/")[3]
                    i = int(query.get("i", ["-1"])[0])
                    j = int(query.get("j", ["-1"])[0])
                    detail = manager.pair_detail(job_id, i, j)
                    if detail is None:
                        self._send_json(
                            {"error": "Pair not found or job not finished."},
                            404)
                    else:
                        self._send_json(detail)
                elif path.startswith("/api/jobs/"):
                    job_id = path.split("/")[3]
                    job = manager.jobs.get(job_id)
                    if job is None:
                        self._send_json({"error": "Job not found."}, 404)
                    else:
                        self._send_json({
                            "job_id": job["job_id"],
                            "status": job["status"],
                            "stage": job["stage"],
                            "progress_percent": job["progress_percent"],
                            "error": job["error"],
                            "result": job["result"],
                        })
                else:
                    self._send_json({"error": "Not found."}, 404)
            except (ValueError, OSError) as error:
                self._send_json({"error": str(error)}, 400)

        def do_POST(self):
            if rate_limited("analyze", self.client_address[0]):
                self._send_json({"error": "Too many analyses. Wait a minute."}, 429)
                return
            parsed = urlparse(self.path)
            if parsed.path != "/api/analyze":
                self._send_json({"error": "Not found."}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json(
                    {"error": "Request is empty or too large."}, 400)
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                documents, threshold, compare = validate_documents(payload)
            except (ValueError, UnicodeDecodeError) as error:
                self._send_json({"error": str(error)}, 400)
                return
            job_id = manager.start_job(documents, threshold, compare)
            if job_id is None:
                self._send_json(
                    {"error": "Another analysis is already running. "
                              "Please wait for it to finish."}, 409)
                return
            self._send_json({"job_id": job_id}, 202)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="CopyCatch server")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()

    comm = MPI.COMM_WORLD if MPI is not None else None
    rank = comm.Get_rank() if comm is not None else 0
    size = comm.Get_size() if comm is not None else 1

    if rank != 0:
        worker_loop(comm)
        return

    manager = JobManager(comm)
    try:
        server = ThreadingHTTPServer(
            (args.host, args.port), make_handler(manager))
    except OSError as error:
        print(f"Could not start on {args.host}:{args.port} "
              f"({error.strerror or error}).")
        print("Is another server already running? Stop it, or use "
              "--port with a different number.")
        if comm is not None:
            for worker in range(1, size):
                comm.send({"type": "stop"}, dest=worker, tag=TASK_TAG)
        return

    print("CopyCatch - Distributed Assignment Similarity Checker",
          flush=True)
    print(f"Open in your browser: http://{args.host}:{args.port}/",
          flush=True)
    if size > 1:
        print(f"MPI mode: {size} processes "
              f"(rank 0 = web server, ranks 1-{size - 1} = workers)",
              flush=True)
    else:
        print("Single-process demo mode (no MPI workers).", flush=True)
        print("For MPI mode run:  mpiexec -n 4 python app.py", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping CopyCatch...")
    finally:
        if comm is not None:
            for worker in range(1, size):
                comm.send({"type": "stop"}, dest=worker, tag=TASK_TAG)
        server.server_close()


if __name__ == "__main__":
    main()
