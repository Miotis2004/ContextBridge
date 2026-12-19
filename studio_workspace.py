"""Studio-side private SSH worker. One project per connection."""
import difflib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
import tempfile

from e003f import DISK, infer

LIMIT = 32768


def label(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_. -]{0,99}", name):
        raise ValueError("Expected a simple project or session name")
    return name


def directory(base, name):
    p = base / label(name)
    if p.is_symlink():
        raise ValueError("Symlink directory refused")
    p.mkdir(mode=0o700, exist_ok=True)
    return p


class Workspace:
    def __init__(self, disk, project, session, smoke=False):
        self.project, self.session = label(project), label(session)
        dev = directory(disk, "Development")
        root = dev / self.project
        if smoke:
            root.mkdir(mode=0o700)  # Never reuse an existing project for a smoke test.
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Select an existing project directory under Development")
        self.root = root
        store = directory(directory(directory(disk, "AI"), "ContextBridge"), "Sessions")
        db = store / "tasks.sqlite3"
        if db.is_symlink():
            raise ValueError("Symlink database refused")
        self.db = sqlite3.connect(db)
        self.db.execute("""CREATE TABLE IF NOT EXISTS events(
            id INTEGER PRIMARY KEY, project TEXT, session TEXT, kind TEXT,
            body TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)""")

    def record(self, kind, data):
        with self.db:
            return self.db.execute(
                "INSERT INTO events(project,session,kind,body) VALUES (?,?,?,?)",
                (self.project, self.session, kind, json.dumps(data))).lastrowid

    def event(self, number):
        row = self.db.execute("SELECT kind,body FROM events WHERE id=? AND project=? AND session=?",
                              (number, self.project, self.session)).fetchone()
        if not row:
            raise ValueError("Unknown event for this session")
        return dict(kind=row[0], data=json.loads(row[1]))

    def history(self, query):
        rows = self.db.execute("""SELECT id,created,kind,body FROM events
            WHERE project=? AND session=? ORDER BY id DESC""", (self.project, self.session))
        matches = []
        for i, date, kind, body in rows:
            data = json.loads(body)
            text = json.dumps(data, ensure_ascii=False)
            if query.casefold() in text.casefold():
                matches.append(dict(id=i, created=date, kind=kind,
                                    preview=str(data.get("task", data.get("file", "")))[:120]))
                if len(matches) == 20:
                    break
        return matches

    def target(self, name):
        p = self.root
        for part in name.split("/"):
            p = p / label(part)
            if p.is_symlink():
                raise ValueError("Symlink path refused")
        if not p.parent.is_dir() or not p.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Invalid parent")
        return p

    def read(self, name):
        path = self.target(name)
        if not path.exists():
            return None
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > LIMIT:
            raise ValueError("Expected a small regular text file")
        with path.open("rb") as f:
            raw = f.read(LIMIT+1)
        if len(raw) > LIMIT or b"\0" in raw:
            raise ValueError("Binary or oversized file")
        return raw.decode("utf-8")

    def propose(self, name, before, after):
        if not after.strip() or len(after.encode()) > LIMIT or "\0" in after:
            raise ValueError("Empty, binary or oversized proposal")
        if name.endswith(".py"):
            compile(after, name, "exec")
        if self.read(name) != before:
            raise ValueError("Stale source")
        diff = "".join(difflib.unified_diff((before or "").splitlines(True),
                       after.splitlines(True), "old/"+name, "new/"+name))
        data = dict(file=name, before=before, after=after, diff=diff)
        return dict(proposal=self.record("proposal", data), diff=diff)

    def apply(self, number):
        event = self.event(number)
        if event["kind"] != "proposal":
            raise ValueError("Expected a proposal ID")
        data = event["data"]
        name = data["file"]
        dest = self.target(name)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            tmp_path.write_bytes(data["after"].encode())
            if self.read(name) != data["before"]:
                raise ValueError("File changed since review")
            if data["before"] is None:
                with dest.open("xb") as new:
                    new.write(data["after"].encode())
            else:
                tmp_path.chmod(dest.stat().st_mode & 0o777)
                os.replace(tmp_path, dest)
        finally:
            tmp_path.unlink(missing_ok=True)
        return dict(file=name, applied=number, event=self.record("applied", dict(file=name, id=number)))

    def dispatch(self, op, params):
        if op == "infer":
            self.record("request", params)
            result = infer(params["prompt"], limit=1024)
            return dict(event=self.record("response", result), result=result)
        funcs = dict(read=self.read, propose=self.propose, apply=self.apply,
                     history=self.history, event=self.event)
        return funcs[op](**params)


def serve(disk):
    os.umask(0o077)
    ws = None
    for line in sys.stdin:
        try:
            req = json.loads(line)
            if ws is None:
                if req["op"] != "open":
                    raise ValueError("Open a project first")
                ws = Workspace(disk, **req["params"])
                value = dict(root=str(ws.root))
            else:
                value = ws.dispatch(req["op"], req["params"])
            reply = dict(value=value)
        except Exception as exc:
            reply = dict(error=f"{type(exc).__name__}: {exc}")
        print(json.dumps(reply), flush=True)
    if ws:
        ws.db.close()


if __name__ == "__main__":
    if not os.path.ismount(DISK):
        sys.exit("Samsung drive is not mounted")
    serve(DISK)
