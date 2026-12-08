"""Durable screening events with a replaceable benchmark report."""
import json
import os

from ml.preprocessing.pipeline import atomic, jsonbytes


class ScreeningLedger:
    def __init__(self, report, journal):
        self.report = report
        self.journal = journal
        self.pending = 0
        self.publish_seconds = 0
        self.deferred = 0
        if not journal.exists():
            previous = report.read_bytes() if report.exists() else b""
            legacy = report.with_suffix(".jsonl.partial")
            if legacy.exists():
                staged = legacy.read_bytes()
                # Import only a complete extension of the preceding snapshot.
                if staged.startswith(previous) and staged.endswith(b"\n"):
                    try:
                        self._decode(staged)
                    except (ValueError, TypeError):
                        pass
                    else:
                        previous = staged
            self._decode(previous)
            atomic(journal, previous.rstrip(b"\n")+b"\n" if previous else b"")
        data = journal.read_bytes()
        complete = data[:data.rfind(b"\n")+1]
        self.events = self._decode(complete)
        if complete != data:
            with journal.open("r+b") as stream:
                stream.truncate(len(complete))
                stream.flush()
                os.fsync(stream.fileno())
        self.current = {row["model"]: row for row in self.events}

    @staticmethod
    def _decode(data):
        events = [json.loads(line) for line in data.splitlines()]
        if any(not isinstance(row, dict) or not isinstance(row.get("model"), str)
               or not isinstance(row.get("status"), str) for row in events):
            raise ValueError("Invalid screening event")
        return events

    def append(self, model, status, target):
        event = dict(model=model, status=status, target=target)
        with self.journal.open("ab") as stream:
            stream.write(jsonbytes(event)+b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.events.append(event)
        self.current[model] = event
        self.pending += 1
        if self.pending >= 10:
            self.publish()

    def reconcile(self, models, target):
        models = set(models)
        for model in sorted(models):
            if self.current.get(model, {}).get("status") != "accepted":
                self.append(model, "accepted", target)
        for model, row in list(self.current.items()):
            if row["status"] == "accepted" and model not in models:
                self.append(model, "unpublished", target)

    def publish(self):
        import time
        start = time.perf_counter()
        try:
            atomic(self.report, b"".join(jsonbytes(row)+b"\n" for row in self.events))
        except OSError as exc:
            self.deferred += 1
            print(f"Screening report deferred ({exc}). Candidate journal is current.", flush=True)
        finally:
            self.pending = 0
            self.publish_seconds += time.perf_counter()-start
