"""Remote file systems over SSH: browse folders on another machine and open the data there.

A remote path is written like scp: ``host:/abs/path`` or ``host:~/path`` (``host`` an alias from ~/.ssh/config or
``user@host``), or ``ssh://[user@]host[:port]/abs/path``. Named remotes (``remote_add``) are kept in
~/.moorlight/remotes.json and can be used as ``name:path``.

Everything runs through the system ``ssh`` binary, so ~/.ssh/config (ProxyJump, keys, agent, Kerberos,
ControlMaster) applies. Connections are non-interactive (BatchMode): a host that wants a password or a one-time code
has to be logged in once from a terminal with a shared connection (ControlMaster), which Moorlight then reuses; the
error says how.

Per host, one ssh connection runs a small Python helper on the remote machine (sent over the connection, nothing is
installed) that lists folders and streams files. Cluster login shells can take seconds to start, so this cost is
paid once, not for every folder listing. The helper needs python (2.7 or 3) on the remote machine and stops when
Moorlight exits or after 15 minutes without use.

Opened files are copied to a cache (~/.moorlight/remote/<host>/<path>, the remote path mirrored) and fetched
again only when their size or modification time changed. ``origin`` maps a cached file back to its remote path, so
reloading and saving can go back to the remote machine.
"""
from __future__ import annotations

import collections
import json
import os
import re
import shlex
import subprocess
import threading
import time

ROOT = os.path.expanduser("~/.moorlight")
CACHE = os.path.join(ROOT, "remote")
CONFIG = os.path.join(ROOT, "remotes.json")
CONTROL_DIR = os.path.join(ROOT, "ssh")
IDLE_CLOSE = 15 * 60        # s without use before a helper connection is closed
STALL = 90                  # s without any data from the remote side before a request is given up

# host part: optional user@, then a host name / alias (no leading '-', so it can never be read as an ssh option)
_HOST = r"(?:[A-Za-z0-9_][A-Za-z0-9_.+-]*@)?[A-Za-z0-9_][A-Za-z0-9_.-]*"
_SCP = re.compile(rf"^({_HOST}):(/.*|~.*)$")
_URL = re.compile(rf"^ssh://({_HOST})(?::(\d+))?(/.*)?$")

# The remote helper (python 2.7 / 3.x). Requests are JSON lines on stdin; each answer is a JSON line on stdout,
# for "read" followed by the file's bytes and a JSON trailer line, for "write" preceded by the bytes on stdin.
_HELPER = rb"""
import json, os, stat, sys
rd = getattr(sys.stdin, "buffer", sys.stdin)
wr = getattr(sys.stdout, "buffer", sys.stdout)
def send(o):
    wr.write((json.dumps(o) + "\n").encode("utf-8"))
    wr.flush()
def info(p):
    st = os.stat(p)
    return {"size": st.st_size, "mtime": int(st.st_mtime), "dir": stat.S_ISDIR(st.st_mode), "path": os.path.realpath(p)}
def err(e, p):
    return {"error": "%s: %s" % (getattr(e, "strerror", None) or e, p)}
send({"hello": "moorlight-helper", "version": 1})
while True:
    line = rd.readline()
    if not line:
        break
    q = json.loads(line.decode("utf-8"))
    op, p = q.get("op"), os.path.expanduser(q.get("path") or "~")
    if op == "write":
        n, f, e = q["size"], None, None
        tmp = os.path.join(os.path.dirname(p), "." + os.path.basename(p) + ".moorlight-part")
        try:
            f = open(tmp, "wb")
        except (IOError, OSError) as x:
            e = x
        while n > 0:
            b = rd.read(min(n, 1 << 20))
            if not b:
                sys.exit(1)
            n -= len(b)
            if f:
                f.write(b)
        try:
            if e:
                raise e
            f.close()
            os.rename(tmp, p)
            send(info(p))
        except (IOError, OSError) as x:
            send(err(x, p))
        continue
    try:
        if op == "ls":
            ents = []
            for n in sorted(os.listdir(p)):
                if n.startswith("."):
                    continue
                try:
                    e = info(os.path.join(p, n))
                except (IOError, OSError):
                    continue
                e["name"] = n
                del e["path"]
                ents.append(e)
            send({"path": os.path.realpath(p), "entries": ents})
        elif op == "stat":
            send(info(p))
        elif op == "read":
            f = open(p, "rb")
            o = info(p)
            send(o)
            n = o["size"]
            while n > 0:
                b = f.read(min(n, 1 << 20))
                if not b:
                    break
                wr.write(b)
                n -= len(b)
            if n > 0:
                wr.write(b"\0" * n)
            f.close()
            wr.flush()
            send({"ok": n == 0, "error": "the file changed while it was read" if n else None})
        else:
            send({"error": "unknown request %r" % op})
    except (IOError, OSError) as x:
        send(err(x, p))
"""
_BOOT = 'import sys;b=getattr(sys.stdin,"buffer",sys.stdin);exec(b.read(int(b.readline())))'


class RemoteError(Exception):
    pass


def parse(spec):
    """'host:/path', 'host:~/path' or 'ssh://host[:port]/path' -> (host, port or None, path); None for local paths."""
    if not isinstance(spec, str):
        return None
    s = spec.strip()
    m = _URL.match(s)
    if m:
        return m.group(1), (int(m.group(2)) if m.group(2) else None), m.group(3) or "~"
    m = _SCP.match(s)
    if m:
        return m.group(1), None, m.group(2)
    return None


def spec(host, path, port=None):
    return f"ssh://{host}:{port}{path}" if port else f"{host}:{path}"


class _Conn:
    """One ssh connection running the helper; requests are serialised."""

    def __init__(self, argv, host, port, fail):
        self.host, self.port, self._fail = host, port, fail
        self.lock = threading.Lock()
        self.used = time.time()
        self.err = collections.deque(maxlen=40)
        self.deadline = None         # while a request runs: give up when nothing arrives before this time
        self.proc = subprocess.Popen(argv + [f"python3 -c {shlex.quote(_BOOT)} || python -c {shlex.quote(_BOOT)}"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        threading.Thread(target=self._drain, daemon=True).start()
        threading.Thread(target=self._watch, daemon=True).start()
        with self.lock:
            self._arm(60)
            try:
                self.proc.stdin.write(f"{len(_HELPER)}\n".encode() + _HELPER)
                self.proc.stdin.flush()
            except OSError:
                pass
            # the login shell may print a banner before the helper starts: skip lines until its hello
            for _ in range(500):
                line = self._readline()
                if line.startswith(b'{"hello": "moorlight-helper"'):
                    break
            else:
                self.close()
                raise RemoteError(f"{host}: the helper did not start")
            self._arm(None)

    def _drain(self):
        for line in iter(self.proc.stderr.readline, b""):
            self.err.append(line.decode(errors="replace").rstrip())

    def _watch(self):
        while self.proc.poll() is None:
            time.sleep(1)
            if self.deadline is not None and time.time() > self.deadline:
                self.err.append(f"no answer for {STALL} s")
                self.proc.kill()

    def _arm(self, seconds):
        self.deadline = None if seconds is None else time.time() + seconds

    def alive(self):
        return self.proc.poll() is None

    def _dead(self):
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        time.sleep(0.1)                  # let the stderr reader catch up
        errs = [e for e in self.err if e and not e.startswith("Pseudo-terminal")]
        if self.proc.returncode == 255:
            self._fail(self.host, self.port, "\n".join(errs) or "the connection closed")
        if self.proc.returncode == 127 or any("not found" in e for e in errs[-2:]):
            raise RemoteError(f"{self.host}: browsing needs python (2.7 or 3) on the remote machine, and none was found")
        raise RemoteError(f"{self.host}: the connection stopped ({errs[-1] if errs else 'no message'})")

    def _readline(self):
        line = self.proc.stdout.readline()
        if not line:
            self._dead()
        self._arm(STALL) if self.deadline is not None else None
        return line

    def _read_exact(self, n, sink):
        while n > 0:
            b = self.proc.stdout.read(min(n, 1 << 20))
            if not b:
                self._dead()
            self._arm(STALL)
            sink(b)
            n -= len(b)

    def request(self, q, data=None, sink=None):
        """Send a request and return the JSON answer; for 'read', pass the file's bytes to sink(chunk)."""
        with self.lock:
            self.used = time.time()
            self._arm(STALL)
            try:
                try:
                    self.proc.stdin.write((json.dumps(q) + "\n").encode())
                    if data is not None:
                        for i in range(0, len(data), 1 << 20):
                            self.proc.stdin.write(data[i:i + (1 << 20)])
                            self._arm(STALL)
                    self.proc.stdin.flush()
                except OSError:
                    self._dead()
                out = json.loads(self._readline())
                if q["op"] == "read" and "error" not in out:
                    self._read_exact(out["size"], sink)
                    tail = json.loads(self._readline())
                    if not tail.get("ok"):
                        out = {"error": tail.get("error") or "read failed"}
                return out
            finally:
                self._arm(None)
                self.used = time.time()

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()


class Remotes:
    """SSH access, the named remotes and the local cache of fetched files."""

    def __init__(self, cache=CACHE, config=CONFIG):
        self.cache = cache
        self.config = config
        self._index_path = os.path.join(cache, "index.json")
        self._lock = threading.RLock()
        self._conns: dict[tuple, _Conn] = {}
        self._own_master = {}      # host -> use Moorlight's own ControlMaster (the host has none configured)
        self.progress = lambda text: None     # set by the session: transient progress while copying (status line)
        self.note = lambda text: None         # set by the session: lasting messages (log)
        self.named = self._read(self.config, {})
        self.index = self._read(self._index_path, {})   # local path -> {host, port, path, size, mtime}
        threading.Thread(target=self._reap, daemon=True).start()

    # ------------------------------------------------------------- persistence
    @staticmethod
    def _read(path, default):
        try:
            with open(path) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return default

    def _write(self, path, obj):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(obj, fh, indent=1)
        os.replace(tmp, path)

    # ------------------------------------------------------------- named remotes
    def add(self, name, host, path="~", port=None):
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name or ""):
            raise ValueError("remote name: letters, digits, '.', '_' and '-' only")
        if not re.fullmatch(_HOST, host or ""):
            raise ValueError(f"host {host!r}: use an alias from ~/.ssh/config or user@host")
        path = path or "~"
        if not path.startswith(("/", "~")):
            raise ValueError("start folder must be absolute (/...) or start with ~")
        r = {"host": host, "path": path}
        if port:
            r["port"] = int(port)
        info = self.stat(host, path, port)          # fails with a clear message if the host cannot be reached
        if not info.get("dir"):
            raise ValueError(f"{host}:{path} is not a folder")
        r["path"] = info["path"]
        with self._lock:
            self.named[name] = r
            self._write(self.config, self.named)
        return {"name": name, **r}

    def remove(self, name):
        with self._lock:
            if self.named.pop(name, None) is None:
                raise ValueError(f"no remote named {name!r}")
            self._write(self.config, self.named)

    def resolve(self, s):
        """A remote spec (also 'name:path' / 'name:' for a named remote) -> (host, port, path); None if local."""
        if not isinstance(s, str):
            return None
        m = re.match(r"^([A-Za-z0-9_][A-Za-z0-9_.-]*):(.*)$", s.strip())
        if m and m.group(1) in self.named:
            r = self.named[m.group(1)]
            rest = m.group(2)
            if not rest:
                path = r["path"]
            elif rest.startswith(("/", "~")):
                path = rest
            else:
                path = r["path"].rstrip("/") + "/" + rest
            return r["host"], r.get("port"), path
        return parse(s)

    def is_remote(self, s):
        return self.resolve(s) is not None

    # ------------------------------------------------------------- ssh
    def _ssh_base(self, host, port):
        cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15",
               "-o", "ServerAliveCountMax=4"]
        if port:
            cmd += ["-p", str(int(port))]
        if self._use_own_master(host):
            os.makedirs(CONTROL_DIR, mode=0o700, exist_ok=True)
            cmd += ["-o", "ControlMaster=auto", "-o", f"ControlPath={CONTROL_DIR}/%C", "-o", "ControlPersist=10m"]
        return cmd + ["--", host]

    def _use_own_master(self, host):
        """Share one connection per host. Hosts with their own ControlMaster/ControlPath in ~/.ssh/config keep theirs
        (a master opened there from a terminal, e.g. after a one-time code, is then reused)."""
        if host not in self._own_master:
            own = True
            try:
                out = subprocess.run(["ssh", "-G", "--", host], capture_output=True, text=True, timeout=10).stdout
                cfg = dict(line.split(" ", 1) for line in out.splitlines() if " " in line)
                if cfg.get("controlmaster", "false") not in ("false", "no") or cfg.get("controlpath", "none") != "none":
                    own = False
            except Exception:
                pass
            self._own_master[host] = own
        return self._own_master[host]

    def login_hint(self, host, port=None):
        base = "ssh" + (f" -p {port}" if port else "")
        if self._own_master.get(host, True):
            return f"{base} -fN -o ControlMaster=yes -o ControlPath={CONTROL_DIR}/%C -o ControlPersist=10m {host}"
        return f"{base} -fN {host}"

    def _fail(self, host, port, err):
        lines = [e for e in (err or "").strip().splitlines() if e.strip()]
        text = " ".join(lines)
        msg = lines[-1] if lines else "ssh failed"
        if any(k in text for k in ("Permission denied", "password", "keyboard-interactive", "verification code")):
            msg += (f". Moorlight cannot type passwords or codes: log in once from a terminal with a shared "
                    f"connection, then try again:  {self.login_hint(host, port)}")
        elif "Host key verification failed" in text:
            msg += f". Connect once from a terminal (`ssh {host}`) to accept the host key, then try again."
        raise RemoteError(f"{host}: {msg}")

    def _conn(self, host, port):
        key = (host, port)
        with self._lock:
            c = self._conns.get(key)
            if c is not None and c.alive():
                return c
            self.progress(f"connecting to {host}…")
            c = _Conn(self._ssh_base(host, port), host, port, self._fail)
            self._conns[key] = c
            return c

    def _request(self, host, port, q, data=None, sink=None):
        c = self._conn(host, port)
        try:
            out = c.request(q, data=data, sink=sink)
        except RemoteError:
            with self._lock:
                if self._conns.get((host, port)) is c:
                    del self._conns[(host, port)]
            raise
        if out.get("error"):
            raise RemoteError(f"{host}: {out['error']}")
        return out

    def _reap(self):
        while True:
            time.sleep(60)
            with self._lock:
                for k, c in list(self._conns.items()):
                    if not c.alive() or (time.time() - c.used > IDLE_CLOSE and not c.lock.locked()):
                        del self._conns[k]
                        threading.Thread(target=c.close, daemon=True).start()

    def close(self):
        with self._lock:
            for c in self._conns.values():
                c.close()
            self._conns.clear()

    def stat(self, host, path, port=None):
        return self._request(host, port, {"op": "stat", "path": path})

    def listdir(self, host, path, port=None):
        return self._request(host, port, {"op": "ls", "path": path})

    # ------------------------------------------------------------- cache
    def local_path(self, host, path, port=None):
        """Cache location mirroring the remote absolute path."""
        h = f"{host}_{port}" if port else host
        return os.path.join(self.cache, h.replace("@", "_at_"), path.lstrip("/"))

    def origin(self, local):
        """Remote spec a cached file came from (None for ordinary local files)."""
        e = self.index.get(os.path.abspath(local)) if local else None
        return spec(e["host"], e["path"], e.get("port")) if e else None

    def _remember(self, local, host, port, info):
        with self._lock:
            self.index[local] = {"host": host, "port": port, "path": info["path"], "size": info["size"],
                                 "mtime": info["mtime"]}
            self._write(self._index_path, self.index)

    def fetch(self, s, info=None):
        """Copy a remote file to the cache (only if it changed) and return the local path."""
        host, port, path = self.resolve(s)
        info = info or self.stat(host, path, port)
        if info.get("dir"):
            raise ValueError(f"{s} is a folder")
        local = self.local_path(host, info["path"], port)
        with self._lock:
            known = self.index.get(local)
        if known and os.path.exists(local) and known["size"] == info["size"] and known["mtime"] == info["mtime"] \
                and os.path.getsize(local) == info["size"]:
            return local
        os.makedirs(os.path.dirname(local), exist_ok=True)
        tmp = local + ".part"
        name = os.path.basename(info["path"])
        t0 = last = time.time()
        got, size = [0], info["size"]
        with open(tmp, "wb") as fh:
            def sink(b):
                nonlocal last
                fh.write(b)
                got[0] += len(b)
                if time.time() - last > 1.0 and size:
                    last = time.time()
                    self.progress(f"fetching {name}: {100 * got[0] // size} % of {_mb(size)}")
            try:
                head = self._request(host, port, {"op": "read", "path": info["path"]}, sink=sink)
            except BaseException:
                fh.close()
                _unlink(tmp)
                raise
        os.replace(tmp, local)
        self._remember(local, host, port, head)
        dt = time.time() - t0
        if head["size"] > (4 << 20):
            self.note(f"fetched {name} ({_mb(head['size'])} in {dt:.0f} s)")
        self.progress(f"fetched {name}")
        return local

    def refresh(self, local):
        """Fetch a cached file again if its remote copy changed. Returns the local path (unchanged)."""
        o = self.origin(local)
        return self.fetch(o) if o else local

    def upload(self, local, s):
        """Copy a local file to a remote path (written next to it first, then renamed)."""
        host, port, path = self.resolve(s)
        if path.endswith("/"):
            raise ValueError(f"{s}: give a file name")
        with open(local, "rb") as fh:
            data = fh.read()
        info = self._request(host, port, {"op": "write", "path": path, "size": len(data)}, data=data)
        cached = self.local_path(host, info["path"], port)
        if os.path.abspath(local) != cached:     # keep the cache in step with what is now on the remote side
            os.makedirs(os.path.dirname(cached), exist_ok=True)
            with open(cached, "wb") as fh:
                fh.write(data)
        self._remember(cached, host, port, info)
        return spec(host, info["path"], port)


def _mb(n):
    return f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{n / 1e3:.0f} kB"


def _unlink(p):
    try:
        os.remove(p)
    except OSError:
        pass
