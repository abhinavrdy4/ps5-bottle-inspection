"""Durable, single-consumer Llama jobs. Inference runs outside the vision process."""

import fcntl
import json
import multiprocessing as mp
import os
import resource
import sqlite3
from datetime import datetime, timezone
from time import perf_counter, sleep


def generate_jobs(database, stop):
    os.dup2(2, 1)  # Route native model telemetry away from CLI JSON.
    advisor = None
    with open(str(database) + ".advisor.lock", "a") as lock:
        while not stop.is_set():
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stop.wait(0.1)
                continue
            try:
                with sqlite3.connect(database, timeout=15) as db:
                    row = db.execute(
                        "SELECT record FROM inspections JOIN advice_jobs USING (id) "
                        "ORDER BY advice_jobs.rowid LIMIT 1"
                    ).fetchone()
                if row:
                    record = json.loads(row[0])
                    start = perf_counter()
                    try:
                        if advisor is None:
                            from pathlib import Path

                            from advisor import Advisor

                            advisor = Advisor(Path(__file__).with_name("models"))
                        record["advice"] = advisor.advise(record)
                        record["advice_status"] = (
                            "ready" if record["advice"]["generated_text_accepted"] else "unavailable"
                        )
                        record.pop("advice_error", None)
                    except Exception as error:
                        record.update(
                            advice_status="unavailable", advice_error=str(error)
                        )
                    record["advice_finished_utc"] = datetime.now(
                        timezone.utc
                    ).isoformat(timespec="milliseconds")
                    record["advice_process_peak_mib"] = round(
                        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
                    )
                    record["advice_job_ms"] = round((perf_counter() - start) * 1000, 1)
                    with sqlite3.connect(database, timeout=15) as db:
                        db.execute(
                            "UPDATE inspections SET record=? WHERE id=?",
                            (json.dumps(record), record["id"]),
                        )
                        db.execute(
                            "DELETE FROM advice_jobs WHERE id=?", (record["id"],)
                        )
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
            if not row:
                stop.wait(0.1)


class AdviceWorker:
    def __init__(self, database):
        ctx = mp.get_context("spawn")
        self.stop = ctx.Event()
        self.process = ctx.Process(
            target=generate_jobs, args=(database, self.stop), daemon=True
        )
        self.process.start()

    def wait(self, read, key):
        start = perf_counter()
        while True:
            record = read(key)
            if record["advice_status"] != "pending":
                return record
            if not self.process.is_alive() or perf_counter() - start > 180:
                raise RuntimeError(
                    "Advice worker did not complete. The queued job is saved."
                )
            sleep(0.05)

    def close(self):
        self.stop.set()
        self.process.join(timeout=3)
