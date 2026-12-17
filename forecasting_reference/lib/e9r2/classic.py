"""Parent side of the isolated RF/XGB worker. Network isolation via `unshare -n` when available; reported, never assumed."""
import os, sys, json, subprocess, shutil
HERE = os.path.dirname(os.path.abspath(__file__))

class ClassicRefused(Exception):
    pass


def netns_prefix():
    """Kernel network isolation tiers, tested (never assumed): `unshare -n`, then `unshare -rn` (unprivileged user ns). Returns (prefix_list, mode) with mode None if neither works."""
    if shutil.which("unshare"):
        for pre, mode in ((["unshare", "-n"], "netns:unshare-n"), (["unshare", "-rn"], "netns:unshare-rn")):
            if subprocess.run(pre + ["true"], capture_output=True).returncode == 0:
                return pre, mode
    return [], None

EXPECT_DENIED = ("socket_tcp4", "socket_udp4", "socket_unix", "socket_netlink", "execve", "fork", "read_outside_decoy", "write_new_outside", "write_existing_decoy", "read_etc_hostname")

class ClassicWorker:
    """os_sandbox=True: the worker applies Landlock+seccomp+rlimits to ITSELF before any deserialization; it is spawned lazily in load() (the exact model file is the ONLY readable path).
    The parent REFUSES to send the load request unless (a) the child's own kernel-enforced refusals are all as expected and (b) the parent independently reads /proc/<pid>/status (NoNewPrivs=1, Seccomp=2)
    and (c) the decoy outside the allowlist is byte-identical and no file was created. No fallback."""
    def __init__(self, require_net_isolation=True, python=None, os_sandbox=False, decoy_dir=None):
        self.python = python or sys.executable; self.os_sandbox = os_sandbox; self.decoy_dir = decoy_dir; self.evidence = None; self.p = None
        self.net_isolated = False; self.net_mode = "os_sandbox:landlock+seccomp" if os_sandbox else "audit_hook_only"
        if os_sandbox:
            return
        py = self.python
        cmd = [py, "-I", os.path.join(HERE, "classic_worker.py")]
        pre, mode = netns_prefix()
        self.net_isolated = mode is not None
        self.net_mode = mode or "audit_hook_only"        # the worker ALWAYS installs an audit hook denying sockets/process creation (software barrier)
        if pre: cmd = pre + cmd
        if require_net_isolation and not self.net_isolated:
            raise ClassicRefused("kernel network isolation unavailable (unshare -n / -rn failed)")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd="/", env={"PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}, text=True)

    def _spawn_sandboxed(self, path):
        import hashlib
        cmd = [self.python, "-I", os.path.join(HERE, "classic_worker.py"), "--os-sandbox", "--read", path]
        before = None
        if self.decoy_dir:
            cmd += ["--decoy-dir", self.decoy_dir]
            before = {f: hashlib.sha256(open(os.path.join(self.decoy_dir, f), "rb").read()).hexdigest() for f in sorted(os.listdir(self.decoy_dir))}
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd="/", env={"PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}, text=True)
        r = self._rpc({"op": "selfcheck"})
        st = {}
        for l in open("/proc/%d/status" % self.p.pid):
            if ":" in l:
                k, v = l.split(":", 1); st[k.strip()] = v.strip()
        sc = r.get("selfcheck") or {}
        after = None
        if self.decoy_dir:
            after = {f: hashlib.sha256(open(os.path.join(self.decoy_dir, f), "rb").read()).hexdigest() for f in sorted(os.listdir(self.decoy_dir))}
        ev = {"worker_pid": self.p.pid, "independent_parent_view": {k: st.get(k) for k in ("NoNewPrivs", "Seccomp", "Seccomp_filters", "Uid", "CapEff", "PPid")},
              "child_selfcheck": sc, "apply_report": r.get("apply_report"), "decoy_before": before, "decoy_after": after}
        bad = []
        if st.get("NoNewPrivs") != "1": bad.append("NoNewPrivs!=1")
        if st.get("Seccomp") != "2": bad.append("Seccomp!=2")
        for k in EXPECT_DENIED:
            if k in sc and not str(sc[k]).startswith("DENIED"): bad.append("%s=%s" % (k, sc[k]))
            if self.decoy_dir is None and k.startswith(("read_outside", "write_")): continue
            if k not in sc and not (self.decoy_dir is None and k.startswith(("read_outside", "write_"))): bad.append("missing:" + k)
        if before is not None and before != after: bad.append("decoy changed or file created")
        ev["refusal_checks_failed"] = bad; ev["demonstrated"] = not bad
        self.evidence = ev
        if bad:
            try: self.p.kill()
            except Exception: pass
            raise ClassicRefused("OS isolation not demonstrated: %s" % bad)

    def _rpc(self, o):
        self.p.stdin.write(json.dumps(o) + "\n"); self.p.stdin.flush()
        l = self.p.stdout.readline()
        if not l:
            raise ClassicRefused("worker died: %s" % self.p.stderr.read()[:300])
        return json.loads(l)

    def load(self, path, sha, kind, allow, K=2, record=False):
        if self.os_sandbox:
            if self.p is not None: raise ClassicRefused("sandboxed worker is single-use (one model file per process)")
            self._spawn_sandboxed(path)
        r = self._rpc({"op": "load", "path": path, "sha": sha, "kind": kind, "allow": [list(a) for a in allow], "K": K, "record": record})
        if not r["ok"]:
            raise ClassicRefused(r["err"])
        return r["globals"]

    def predict(self, x):
        r = self._rpc({"op": "predict", "x": x.reshape(-1).tolist(), "shape": list(x.shape)})
        if not r["ok"]:
            raise ClassicRefused(r["err"])
        return r["proba"]

    def nettest(self):
        r = self._rpc({"op": "nettest"}); return r

    def close(self):
        if self.p is None: return
        try:
            self._rpc({"op": "bye"})
        except Exception:
            pass
        self.p.kill()
