"""Offline bottle inspection station. Run 'python app.py --help' for entry points."""

import argparse
import atexit
import io
import json
import os
import resource
import sqlite3
import sys
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter, sleep

from flask import Flask, Response, abort, jsonify, request, send_file
from jobs import AdviceWorker
from PIL import Image, ImageOps, UnidentifiedImageError
from surface import scene
from vision import Detector

ROOT = Path(__file__).resolve().parent
SAMPLES = sorted((ROOT / "samples").glob("*.png"))
DATABASE = Path(os.environ.get("PS5_RESULTS", ROOT / "results")) / "station.sqlite3"


class Station:
    def __init__(self):
        self.detector = Detector.load(ROOT / "reference.npz")
        DATABASE.parent.mkdir(exist_ok=True, parents=True)
        with self.connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS inspections "
                "(id TEXT PRIMARY KEY, record TEXT NOT NULL, preview BLOB NOT NULL)"
            )

            db.execute("CREATE TABLE IF NOT EXISTS advice_jobs (id TEXT PRIMARY KEY)")
            db.execute(
                "INSERT OR IGNORE INTO advice_jobs SELECT id FROM inspections "
                "WHERE json_extract(record, '$.advice_status')='pending'"
            )
        self.worker = AdviceWorker(DATABASE)
        atexit.register(self.worker.close)

    def connect(self):
        return sqlite3.connect(DATABASE, timeout=15)

    def inspect(self, image, source, video_info=None):
        start = perf_counter()
        if image.width * image.height > 20_000_000:
            raise ValueError("Maximum image size is 20 megapixels.")
        image = ImageOps.exif_transpose(image).convert("RGB")
        finding = self.detector.inspect(image)
        ms = round(1000 * (perf_counter() - start), 1)
        record = dict(
            detector_version=3,
            id=uuid.uuid4().hex,
            time=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            source=source,
            width=image.width,
            height=image.height,
            vision_ms=ms,
            **finding,
            advice=None,
            advice_status="pending" if finding["decision"] == "HOLD" else "not needed",
        )
        if video_info:
            record.update(video_info)
        image.thumbnail((850, 850))
        preview = io.BytesIO()
        image.save(preview, format="JPEG", quality=85)
        with self.connect() as db:
            db.execute(
                "INSERT INTO inspections VALUES (?, ?, ?)",
                (record["id"], json.dumps(record), preview.getvalue()),
            )
            if record["advice_status"] == "pending":
                db.execute("INSERT INTO advice_jobs VALUES (?)", (record["id"],))
        return record

    def record(self, key):
        with self.connect() as db:
            row = db.execute(
                "SELECT record FROM inspections WHERE id=?", (key,)
            ).fetchone()
        if row is None:
            raise KeyError(key)
        return json.loads(row[0])

    def advise(self, key):
        record = self.record(key)
        if record["advice_status"] == "unavailable":
            with self.connect() as db:
                db.execute(
                    "UPDATE inspections SET record=json_set(record,'$.advice_status','pending') "
                    "WHERE id=? AND json_extract(record,'$.advice_status')='unavailable'",
                    (key,),
                )
                if db.execute("SELECT changes()").fetchone()[0]:
                    db.execute("INSERT OR IGNORE INTO advice_jobs VALUES (?)", (key,))
        return self.worker.wait(self.record, key)


def make_app(station):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

    @app.get("/")
    def home():
        return send_file(ROOT / "index.html")

    @app.get("/api/log")
    def history():
        with station.connect() as db:
            rows = db.execute(
                "SELECT record FROM inspections ORDER BY rowid DESC LIMIT 100"
            )
            return jsonify([json.loads(r[0]) for r in rows])

    @app.get("/preview/<key>")
    def preview(key):
        with station.connect() as db:
            row = db.execute(
                "SELECT preview FROM inspections WHERE id=?", (key,)
            ).fetchone()
        if row is None:
            abort(404)
        return Response(row[0], mimetype="image/jpeg")

    @app.post("/api/inspect")
    def inspect():
        sample = request.form.get("sample")
        if sample is not None:
            if sample not in [p.name for p in SAMPLES]:
                abort(400, "Unknown sample")
            file, name = ROOT / "samples" / sample, sample
        else:
            upload = request.files.get("image")
            if upload is None:
                abort(400, "Choose an image.")
            file, name = upload.stream, Path(upload.filename or "upload").name[:150]
        try:
            with Image.open(file) as im:
                return jsonify(station.inspect(im, name))
        except (
            ValueError,
            UnidentifiedImageError,
            OSError,
            Image.DecompressionBombError,
        ) as exc:
            return jsonify(error=str(exc)), 422

    @app.post("/api/advice/<key>")
    def advise(key):
        try:
            record = station.advise(key)
        except KeyError:
            abort(404)
        return jsonify(record), 503 if record["advice_status"] == "unavailable" else 200

    return app


def arrivals(path, interval, paced=False):
    """Rearm after a sustained empty belt. Wait for alignment on entry."""
    import av

    with av.open(str(path)) as video:
        due = 0.0
        origin = None
        wall_start = perf_counter()
        logged = False
        first_seen = empty_since = None
        candidate = None
        for frame in video.decode(video=0):
            if frame.time is None:
                raise ValueError("Video requires presentation timestamps.")
            if origin is None:
                origin = frame.time
            stamp = frame.time - origin
            if stamp + 1e-6 < due:
                continue
            due = stamp + interval
            if paced:
                sleep(max(0, wall_start + stamp - perf_counter()))
            image = frame.to_image()
            present, geometry, _ = scene(image)
            if not present:
                empty_since = stamp if empty_since is None else empty_since
                if stamp - empty_since >= 0.12:
                    if candidate is not None:
                        yield candidate[1], candidate[2], wall_start
                        candidate = None
                    logged, first_seen = False, None
                continue
            empty_since = None
            if logged:
                continue
            first_seen = stamp if first_seen is None else first_seen
            if geometry is None:
                # Keep the view with the largest visible silhouette on the light belt.
                histogram = image.convert("L").resize((40, 40)).histogram()
                visible = sum(histogram[:145])
                if candidate is None or visible > candidate[0]:
                    candidate = (visible, image, stamp)
                if stamp - first_seen < 0.45:
                    continue
                _, image, stamp = candidate
            candidate = None
            logged = True
            yield image, stamp, wall_start
        if candidate is not None:
            yield candidate[1], candidate[2], wall_start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--port", type=int, default=8080)
    replay = sub.add_parser("replay", help="Inspect samples or supplied image files.")
    replay.add_argument("paths", nargs="*", type=Path)
    video = sub.add_parser(
        "video", help="Inspect each bottle once, rearming when the belt clears."
    )
    video.add_argument("path", type=Path)
    video.add_argument("--interval", type=float, default=0.08)
    video.add_argument("--paced", action="store_true", help="Replay at source speed.")
    video.add_argument(
        "--events",
        action="store_true",
        help="Emit the immediate inspection and final advisory as distinct events.",
    )
    args = parser.parse_args()
    station = Station()
    if args.cmd == "serve":
        make_app(station).run(host="0.0.0.0", port=args.port, threaded=True)
        return
    # Native ExecuTorch writes telemetry to stdout. Keep CLI output as valid JSON Lines.
    reports = os.fdopen(os.dup(sys.stdout.fileno()), "w")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    output_lock = Lock()

    def emit(record):
        with output_lock:
            print(json.dumps(record), file=reports, flush=True)

    def finish(key, started):
        record = station.worker.wait(station.record, key)
        record["observed_complete_ms"] = round(1000 * (perf_counter() - started), 1)
        record["vision_process_peak_mib"] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
        )
        if args.cmd == "video" and args.events:
            if record["decision"] == "HOLD":
                emit(dict(record, event="advice"))
        else:
            emit(record)
        return record["advice_status"] != "unavailable"

    success = True
    if args.cmd == "video":
        if not 0 < args.interval <= 1:
            parser.error("sample interval must be positive and at most one second")
        pending = deque()
        with ThreadPoolExecutor(max_workers=1) as reporter:
            for number, (image, stamp, origin) in enumerate(
                arrivals(args.path, args.interval, args.paced), 1
            ):
                started = perf_counter()
                record = station.inspect(
                    image, f"{args.path.name} · bottle {number}",
                    dict(bottle_number=number, source_seconds=round(stamp, 3)),
                )
                if args.events:
                    emit(dict(record, event="inspection",
                              logged_wall_ms=round(1000 * (perf_counter() - origin), 1)))
                if not args.events or record["decision"] == "HOLD":
                    pending.append(reporter.submit(finish, record["id"], started))
                while pending and pending[0].done():
                    success = pending.popleft().result() and success
            for future in pending:
                success = future.result() and success
    else:
        for path in args.paths or SAMPLES:
            started = perf_counter()
            with Image.open(path) as image:
                record = station.inspect(image, path.name)
            success = finish(record["id"], started) and success
    if not success:
        raise SystemExit("Inspection saved; one or more advisory jobs failed.")


if __name__ == "__main__":
    main()
