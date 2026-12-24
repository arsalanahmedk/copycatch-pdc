"""Vercel serverless entry point: same CopyCatch API, single-process mode.
True MPI parallel mode runs locally with: mpiexec -n 4 python app.py
"""
import json, os, sys
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import similarity  # noqa: E402
from app import (JobManager, validate_documents, STATIC_DIR,
                 MAX_BODY_BYTES, SECURITY_HEADERS, rate_limited)  # noqa: E402

manager = JobManager(comm=None)
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".js": "application/javascript; charset=utf-8", ".png": "image/png"}

def _json(start, data, status="200 OK"):
    body = json.dumps(data).encode()
    start(status, [("Content-Type", "application/json"),
                   ("Content-Length", str(len(body)))]
                  + list(SECURITY_HEADERS.items()))
    return [body]

def app(environ, start_response):
    parsed = urlparse(environ.get("PATH_INFO", "/"))
    query = parse_qs(environ.get("QUERY_STRING", ""), keep_blank_values=True)
    # Vercel rewrites every route to this function; original path rides
    # in the __path query parameter (see vercel.json).
    path = "/" + query.pop("__path", [""])[0].lstrip("/") \
        if "__path" in query else parsed.path
    method = environ.get("REQUEST_METHOD", "GET")
    client_ip = environ.get("HTTP_X_FORWARDED_FOR", environ.get("REMOTE_ADDR", "?")).split(",")[0].strip()
    if path.startswith("/api/") and rate_limited(
            "analyze" if method == "POST" else "api", client_ip):
        return _json(start_response, {"error": "Too many requests. Wait a minute."},
                     "429 Too Many Requests")
    try:
        if method == "POST" and path == "/api/analyze":
            length = int(environ.get("CONTENT_LENGTH") or 0)
            if length <= 0 or length > MAX_BODY_BYTES:
                return _json(start_response, {"error": "Request is empty or too large."}, "400 Bad Request")
            payload = json.loads(environ["wsgi.input"].read(length).decode())
            documents, threshold, compare = validate_documents(payload)
            job_id = manager.start_job(documents, threshold, compare)
            if job_id is None:
                return _json(start_response, {"error": "Another analysis is already running."}, "409 Conflict")
            return _json(start_response, {"job_id": job_id}, "202 Accepted")
        if path in ("/", "/index.html"):
            return _file(start_response, STATIC_DIR / "index.html")
        if path.startswith("/static/"):
            req = (STATIC_DIR / path[len("/static/"):]).resolve()
            if STATIC_DIR.resolve() not in req.parents or not req.is_file():
                return _json(start_response, {"error": "File not found."}, "404 Not Found")
            return _file(start_response, req)
        if path == "/api/status":
            return _json(start_response, manager.status())
        if path == "/api/sample":
            return _json(start_response, {"documents": similarity.sample_documents()})
        if path == "/api/large-sample":
            return _json(start_response, {"documents": similarity.large_documents(int(query.get("count", ["200"])[0]))})
        if path == "/api/history":
            return _json(start_response, {"history": manager.history()})
        if path.startswith("/api/jobs/") and path.endswith("/pair"):
            detail = manager.pair_detail(path.split("/")[3], int(query.get("i", ["-1"])[0]), int(query.get("j", ["-1"])[0]))
            if detail is None:
                return _json(start_response, {"error": "Pair not found or job not finished."}, "404 Not Found")
            return _json(start_response, detail)
        if path.startswith("/api/jobs/"):
            job = manager.jobs.get(path.split("/")[3])
            if job is None:
                return _json(start_response, {"error": "Job not found."}, "404 Not Found")
            return _json(start_response, {k: job[k] for k in
                         ("job_id", "status", "stage", "progress_percent", "error", "result")})
        return _json(start_response, {"error": "Not found."}, "404 Not Found")
    except (ValueError, OSError) as error:
        return _json(start_response, {"error": str(error)}, "400 Bad Request")

def _file(start, path):
    body = path.read_bytes()
    start("200 OK", [("Content-Type", TYPES.get(path.suffix, "application/octet-stream")),
                     ("Content-Length", str(len(body))), ("Cache-Control", "no-store")]
                  + list(SECURITY_HEADERS.items()))
    return [body]
