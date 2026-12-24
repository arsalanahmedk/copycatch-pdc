"""
Automatic tests for CopyCatch.

Run:  python -m unittest test_project -v
"""

import json
import socket
import subprocess
import sys
import time
import unittest
import urllib.request
import urllib.error

import app as copycatch
import similarity
import ml_judge


class TestSimilarity(unittest.TestCase):
    def test_tokenize_removes_stopwords(self):
        tokens = similarity.tokenize("The parallel program is fast and reliable.")
        self.assertNotIn("the", tokens)
        self.assertNotIn("is", tokens)
        self.assertIn("parallel", tokens)

    def test_identical_documents_score_100(self):
        text = "Parallel computing divides work among processor cores."
        profiles = similarity.build_profiles([text, text])
        self.assertEqual(
            similarity.pair_score(profiles[0], profiles[1])["similarity"],
            100.0)

    def test_unrelated_documents_score_low(self):
        profiles = similarity.build_profiles([
            "Parallel computing divides work among processor cores.",
            "Cooking rice needs water, salt, heat and patience.",
        ])
        score = similarity.pair_score(profiles[0], profiles[1])["similarity"]
        self.assertLess(score, 10)

    def test_sample_class_finds_the_copies(self):
        documents = similarity.sample_documents()
        profiles = similarity.build_profiles(
            [document["text"] for document in documents])
        scored = sorted(
            ((similarity.pair_score(profiles[i], profiles[j])["similarity"],
              documents[i]["name"], documents[j]["name"])
             for i, j in similarity.all_pairs(len(documents))),
            reverse=True)
        # The two planted copies must be the top two pairs, clearly
        # above every honest pair.
        self.assertGreater(scored[0][0], 80)
        self.assertGreater(scored[1][0], 75)
        self.assertLess(scored[3][0], 25)

    def test_common_sentences_are_evidence(self):
        documents = similarity.sample_documents()
        matches = similarity.common_sentences(
            documents[0]["text"], documents[1]["text"])
        self.assertGreaterEqual(len(matches), 3)

    def test_large_dataset_is_deterministic_with_planted_copies(self):
        first = similarity.large_documents(200)
        second = similarity.large_documents(200)
        self.assertEqual(first, second)
        profiles = similarity.build_profiles(
            [document["text"] for document in first])
        best = max(
            similarity.pair_score(profiles[i], profiles[j])["similarity"]
            for i, j in similarity.all_pairs(len(first)))
        self.assertGreater(best, 85)

    def test_pair_count_formula(self):
        self.assertEqual(len(similarity.all_pairs(50)), 1225)
        self.assertEqual(len(similarity.all_pairs(200)), 19900)


class TestValidation(unittest.TestCase):
    def test_rejects_too_few_documents(self):
        with self.assertRaises(ValueError):
            copycatch.validate_documents(
                {"documents": [{"name": "A", "text": "x" * 30}]})

    def test_rejects_short_text_and_bad_threshold(self):
        documents = [
            {"name": "A", "text": "short"},
            {"name": "B", "text": "y" * 30},
        ]
        with self.assertRaises(ValueError):
            copycatch.validate_documents({"documents": documents})
        documents[0]["text"] = "x" * 30
        with self.assertRaises(ValueError):
            copycatch.validate_documents(
                {"documents": documents, "threshold": 500})

    def test_duplicate_names_are_made_unique(self):
        documents, _, _ = copycatch.validate_documents({"documents": [
            {"name": "Ali", "text": "parallel computing " * 5},
            {"name": "Ali", "text": "distributed computing " * 5},
        ]})
        self.assertNotEqual(documents[0]["name"], documents[1]["name"])


class FakeStatus:
    def __init__(self):
        self._source = None

    def Get_source(self):
        return self._source

    def Get_tag(self):
        return copycatch.RESULT_TAG


class FakeMPI:
    ANY_SOURCE = -1
    ANY_TAG = -1
    Status = FakeStatus


class FakeComm:
    """Simulates MPI workers in-process, replying out of order."""

    def __init__(self, size=4):
        self._size = size
        self.pending = []
        self.profiles = {}

    def Get_size(self):
        return self._size

    def Get_rank(self):
        return 0

    def send(self, task, dest, tag):
        if task["type"] == "load_profiles":
            self.profiles[dest] = task["profiles"]
            result = {"type": "loaded", "documents": len(task["profiles"])}
        elif task["type"] == "pairs":
            profiles = self.profiles[dest]
            result = {"type": "pairs", "results": [
                {"i": i, "j": j,
                 **similarity.pair_score(profiles[i], profiles[j])}
                for i, j in task["pairs"]]}
        else:
            raise AssertionError(task)
        result["worker_rank"] = dest
        result["seconds"] = 0.001
        self.pending.append((dest, result))

    def recv(self, source, tag, status):
        assert self.pending, "master received with nothing pending (deadlock)"
        worker, result = self.pending.pop()  # LIFO = out-of-order arrival
        status._source = worker
        return result


class TestMPIJobLogic(unittest.TestCase):
    def test_dynamic_assignment_covers_every_pair_once(self):
        original = copycatch.MPI
        copycatch.MPI = FakeMPI
        try:
            manager = copycatch.JobManager(comm=FakeComm(4))
            documents = similarity.sample_documents()
            result = manager._analyse("test", documents, 25, False)
        finally:
            copycatch.MPI = original
        self.assertEqual(result["execution_mode"], "MPI")
        self.assertEqual(result["comparisons"], 91)  # 14 x 13 / 2
        self.assertEqual(result["workers_used"], 3)
        self.assertEqual(
            sum(worker["pairs"] for worker in result["worker_stats"]), 91)
        self.assertGreaterEqual(result["flagged_count"], 2)


class TestHTTPIntegration(unittest.TestCase):
    """Start the real server and use it exactly like the frontend."""

    def _request(self, port, path, payload=None):
        url = f"http://127.0.0.1:{port}{path}"
        if payload is None:
            with urllib.request.urlopen(url, timeout=10) as response:
                return response.status, response.read().decode()
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode()

    def test_full_frontend_flow(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        process = subprocess.Popen(
            [sys.executable, "app.py", "--port", str(port)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        try:
            deadline = time.time() + 15
            while True:
                try:
                    status, body = self._request(port, "/api/status")
                    break
                except OSError:
                    if time.time() > deadline:
                        raise
                    time.sleep(0.2)
            self.assertEqual(status, 200)
            self.assertIn("mode", json.loads(body))

            # Frontend page and assets are served.
            status, body = self._request(port, "/")
            self.assertEqual(status, 200)
            self.assertIn("CopyCatch", body)
            status, _ = self._request(port, "/static/app.js")
            self.assertEqual(status, 200)
            # Path traversal must not escape the static folder.
            try:
                status, _ = self._request(port, "/static/../app.py")
                self.assertEqual(status, 404)
            except urllib.error.HTTPError as error:
                self.assertEqual(error.code, 404)

            # Sample -> analyse -> poll -> evidence -> history.
            _, body = self._request(port, "/api/sample")
            documents = json.loads(body)["documents"]
            status, body = self._request(port, "/api/analyze", {
                "documents": documents,
                "threshold": 25,
                "compare_sequential": True,
            })
            self.assertEqual(status, 202)
            job_id = json.loads(body)["job_id"]

            deadline = time.time() + 30
            while True:
                _, body = self._request(port, f"/api/jobs/{job_id}")
                job = json.loads(body)
                if job["status"] != "running":
                    break
                self.assertLess(time.time(), deadline)
                time.sleep(0.2)
            self.assertEqual(job["status"], "done")
            result = job["result"]
            self.assertEqual(result["documents"], 14)
            self.assertEqual(result["comparisons"], 91)
            self.assertGreaterEqual(result["flagged_count"], 2)

            top = result["top_pairs"][0]
            _, body = self._request(
                port, f"/api/jobs/{job_id}/pair?i={top['i']}&j={top['j']}")
            detail = json.loads(body)
            self.assertGreaterEqual(len(detail["common_sentences"]), 1)

            _, body = self._request(port, "/api/history")
            self.assertGreaterEqual(len(json.loads(body)["history"]), 1)

            # Wrong input gets a clean 400, not a crash.
            status, body = self._request(port, "/api/analyze", {
                "documents": [{"name": "Only", "text": "x" * 40}],
            })
            self.assertEqual(status, 400)
            self.assertIn("error", json.loads(body))
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            if process.stdout is not None:
                process.stdout.close()



class SecurityTests(unittest.TestCase):
    def test_security_headers_defined(self):
        for header in ("Content-Security-Policy", "X-Frame-Options",
                       "X-Content-Type-Options", "Referrer-Policy"):
            self.assertIn(header, copycatch.SECURITY_HEADERS)
        self.assertIn("frame-ancestors 'none'",
                      copycatch.SECURITY_HEADERS["Content-Security-Policy"])

    def test_rate_limit_blocks_after_limit(self):
        ip = "203.0.113.99"
        results = [copycatch.rate_limited("analyze", ip, limit=3, now=1000.0)
                   for _ in range(5)]
        self.assertEqual(results, [False, False, False, True, True])
        # A different IP is unaffected; window resets after a minute.
        self.assertFalse(copycatch.rate_limited(
            "analyze", "203.0.113.100", limit=3, now=1000.0))
        self.assertFalse(copycatch.rate_limited(
            "analyze", ip, limit=3, now=1061.0))

    def test_oversized_and_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            copycatch.validate_documents({"documents": [
                {"name": "A", "text": "x" * 70000},
                {"name": "B", "text": "y" * 100}]})
        with self.assertRaises(ValueError):
            copycatch.validate_documents({"documents": [
                {"name": str(i), "text": "word " * 20}
                for i in range(301)]})



class MLJudgeTests(unittest.TestCase):
    def test_trained_model_exists_and_judges_copies_high(self):
        model = ml_judge.load_model()
        self.assertIsNotNone(model)
        docs = similarity.sample_documents()
        profiles = similarity.build_profiles([d["text"] for d in docs])
        names = [d["name"] for d in docs]
        i, j = names.index("Ali Raza"), names.index("Fatima Noor")
        self.assertGreater(
            ml_judge.judge(model, "", "", profiles[i], profiles[j]), 90)

    def test_judge_keeps_honest_pairs_low(self):
        model = ml_judge.load_model()
        docs = similarity.sample_documents()
        profiles = similarity.build_profiles([d["text"] for d in docs])
        honest = [ml_judge.judge(model, "", "", profiles[i], profiles[j])
                  for i in range(len(docs)) for j in range(i + 1, len(docs))]
        # Only the two planted copies may score high.
        self.assertEqual(sum(1 for p in honest if p >= 50), 2)


if __name__ == "__main__":
    unittest.main()
