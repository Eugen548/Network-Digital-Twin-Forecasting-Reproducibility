# lifecycle.py - sensor lifecycle derivation (READ_ONLY on ETAPA6 archives and ETAPA7 release).
# For each pilot run and each hw01-local capture process (roles pcap_capture / gateway_pcap_capture):
#   start_est_ns = btime*1e9 + starttime_ticks * 1e9 / CLK_TCK      (10 ms resolution at CLK_TCK=100)
# VERIFIED only if: ticks present, hw01 current boot predates the run launch (btime*1e9 < launch_ns),
# launch_ns from the archived launch record equals the release run_record launch_ns (if both present),
# and start_est lies within [launch_ns - 120 s, launch_ns + 600 s].
# Remote sensors (vprod tap on hw03) and the benign overlay capture have no convertible lifecycle evidence
# here -> not listed (builder uses first-packet start, conservative).
# Nothing from resource 'command' fields is copied or printed.
import os, re, json, socket, datetime, glob
from .common import WS75, REL, ARCH, NS, TEST_ROOT, cjson, sha, write_excl
from .c01_admission import GuardedRelease, admit

PCAP_ROLES = ("pcap_capture", "gateway_pcap_capture")
MEMBER_OK = ("s01_full.pcap", "s03_full.pcap", "s04_gateway.pcap")


def host_clock():
    ps = os.environ.get("E75_TEST_PROC_STAT", "/proc/stat") if TEST_ROOT else "/proc/stat"
    bt = None
    for ln in open(ps):
        if ln.startswith("btime "):
            bt = int(ln.split()[1])
    tck = int(os.environ.get("E75_TEST_CLK_TCK", "0")) if TEST_ROOT and os.environ.get("E75_TEST_CLK_TCK") else os.sysconf("SC_CLK_TCK")
    return bt, tck


def _find_key(o, key):
    if isinstance(o, dict):
        if key in o and isinstance(o[key], int):
            return o[key]
        for v in o.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    elif isinstance(o, list):
        for v in o:
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def _resources(o, found):
    if isinstance(o, dict):
        md = o.get("metadata")
        if isinstance(md, dict) and md.get("role") in PCAP_ROLES and isinstance(md.get("output"), str):
            found.append(o)
        for v in o.values():
            _resources(v, found)
    elif isinstance(o, list):
        for v in o:
            _resources(v, found)


def archive_files(run_id, src_dir):
    cand = []
    if src_dir:
        cand.append(os.path.join(ARCH, src_dir, "files"))
    cand += sorted(glob.glob(os.path.join(ARCH, "ETAPA6_RUN_CHECKPOINT_%s_*" % run_id, "files")))
    for c in cand:
        if os.path.isfile(os.path.join(c, "canonical-operational", "resources", run_id + ".json")):
            return c
    return None


KEY_RX = re.compile(r"(?i)(vprod|remote|tap|capture|stop|start|end|duration|captured|dropped|interface|first|last|_ns$)")
BAD_KEY = re.compile(r"(?i)(command|cmd|key|pass|secret|token|cred|auth|cert|ssh)")
SAFE_STR = re.compile(r"^[A-Za-z0-9_.:+-]{1,40}$")
LOG_RX = re.compile(r"(packets captured|received by filter|dropped by kernel|listening on)")


def _scan(o, path, out):
    if len(out) >= 80:
        return
    if isinstance(o, dict):
        for k, v in o.items():
            if BAD_KEY.search(str(k)):
                continue
            _scan(v, path + "." + str(k), out)
    elif isinstance(o, list):
        for i, v in enumerate(o[:50]):
            _scan(v, "%s[%d]" % (path, i), out)
    elif KEY_RX.search(path) and "vprod" in path.lower():
        if isinstance(o, (int, float)) and not isinstance(o, bool):
            out.append([path, o])
        elif isinstance(o, str) and SAFE_STR.match(o):
            out.append([path, o])


def d3_vprod_evidence(fdir, res):
    """D3: point check of lifecycle evidence for the S04 vprod capture (READ_ONLY; no command fields)."""
    ev = {"resources": [], "artifact_fields": [], "capture_stats_lines": [], "findings": []}
    stack = [res]
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            md = o.get("metadata")
            if isinstance(md, dict) and ("vprod" in str(md.get("output", "")).lower() or "vprod" in str(md.get("role", "")).lower()):
                ev["resources"].append({"role": str(md.get("role"))[:40], "output": os.path.basename(str(md.get("output", "")))[:60],
                                        "kind": str(o.get("kind"))[:20], "starttime_ticks_present": _find_key(o.get("evidence", o), "starttime_ticks") is not None})
            stack.extend(o.values())
        elif isinstance(o, list):
            stack.extend(o)
    ra = os.path.join(fdir, "run-artifacts")
    if os.path.isdir(ra):
        for fn in sorted(os.listdir(ra)):
            p = os.path.join(ra, fn)
            if fn.endswith(".json") and os.path.getsize(p) < 5_000_000:
                try:
                    _scan(json.loads(open(p, "rb").read()), fn, ev["artifact_fields"])
                except Exception:
                    pass
            elif "vprod" in fn.lower() and (fn.endswith(".log") or fn.endswith(".txt")) and os.path.getsize(p) < 1_000_000:
                for ln in open(p, "rb").read().decode("ascii", "replace").splitlines():
                    if LOG_RX.search(ln):
                        ev["capture_stats_lines"].append([fn, re.sub(r"[^ -~]", "?", ln)[:120]])
    if not ev["resources"]:
        ev["findings"].append("NO_VPROD_PROCESS_RESOURCE")
    elif any(r["starttime_ticks_present"] for r in ev["resources"]):
        ev["findings"].append("VPROD_RESOURCE_WITH_TICKS_REMOTE_CLOCK_NOT_CONVERTED")
    else:
        ev["findings"].append("VPROD_RESOURCE_WITHOUT_TICKS")
    ev["findings"].append("VPROD_ARTIFACT_TIME_FIELDS:%d" % len(ev["artifact_fields"]))
    ev["findings"].append("VPROD_CAPTURE_STATS_LINES:%d" % len(ev["capture_stats_lines"]))
    return ev


def derive(sel, G, bt, tck):
    runs, diag = {}, []
    for r in sel:
        rid = r["run_id"]
        rr = json.loads(G.read("zone_C_control/%s/run_record.json" % r["run_key"], "launch_ns_and_archive_dir(control_only)"))
        launch_rel = (rr.get("temporal_inventory_j1") or {}).get("launch_ns")
        fdir = archive_files(rid, rr.get("source_archive_dir"))
        ent = {"launch_ns": launch_rel, "archive_files_dir": fdir, "sensors": {}, "notes": []}
        if not fdir:
            ent["notes"].append("ARCHIVE_RESOURCES_NOT_FOUND")
            runs[rid] = ent
            diag.append((rid, "NO_ARCHIVE"))
            continue
        res = json.loads(open(os.path.join(fdir, "canonical-operational", "resources", rid + ".json"), "rb").read())
        lr_p = os.path.join(fdir, "launch-records", rid + ".launch.json")
        launch_arch = _find_key(json.loads(open(lr_p, "rb").read()), "launch_ns") if os.path.isfile(lr_p) else None
        ent["launch_ns_archive"] = launch_arch
        launch = launch_arch if launch_arch is not None else launch_rel
        found = []
        _resources(res, found)
        roles = []
        for o in found:
            md = o["metadata"]
            member = os.path.basename(md["output"])
            roles.append("%s->%s" % (md["role"], member))
            ticks = _find_key(o.get("evidence", o), "starttime_ticks")
            st = {"role": md["role"], "starttime_ticks": ticks, "resolution_ns": (NS // tck) if tck else None,
                  "method": "btime*1e9 + starttime_ticks*1e9/CLK_TCK (hw01 /proc)"}
            if member not in MEMBER_OK:
                st["status"] = "UNVERIFIED_UNEXPECTED_MEMBER"
            elif ticks is None or bt is None or not tck:
                st["status"] = "UNVERIFIED_NO_TICKS"
            elif launch is None or not (bt * NS < launch):
                st["status"] = "UNVERIFIED_BOOT_NOT_BEFORE_LAUNCH"
            elif launch_arch is not None and launch_rel is not None and launch_arch != launch_rel:
                st["status"] = "UNVERIFIED_LAUNCH_MISMATCH"
            else:
                est = bt * NS + ticks * NS // tck
                st["start_est_ns"] = est
                st["start_minus_launch_s"] = (est - launch) / NS
                st["status"] = "VERIFIED" if (launch - 120 * NS) <= est <= (launch + 600 * NS) else "UNVERIFIED_IMPLAUSIBLE"
            if member in ent["sensors"]:
                st["status"] = "UNVERIFIED_DUPLICATE_RESOURCE"
            ent["sensors"][member] = st
        ent["roles_found"] = sorted(roles)
        if r.get("scenario") == "S04" or r.get("configuration") in ("C5", "C6"):
            ent["d3_vprod_evidence"] = d3_vprod_evidence(fdir, res)
        runs[rid] = ent
        diag.append((rid, ",".join("%s:%s" % (m, v["status"]) for m, v in sorted(ent["sensors"].items()))))
    return runs, diag


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="full", choices=("pilot", "full", "validation", "testing"))
    a = ap.parse_args(argv)
    if not TEST_ROOT and socket.gethostname().split(".")[0] != "hw01":
        print("FAIL host")
        return 2
    bt, tck = host_clock()
    G = GuardedRelease(REL)
    sel, adm = admit(G, a.mode)
    runs, diag = derive(sel, G, bt, tck)
    doc = {"schema": "paper1-etapa75-sensor-lifecycle-v02", "mode": a.mode, "host": "hw01", "btime_s": bt, "clk_tck": tck,
           "rule": "VERIFIED iff ticks present, btime*1e9 < launch_ns, launch records agree, start within [launch-120s, launch+600s]",
           "scope": "hw01-local capture processes only; remote/benign sensors -> first-packet start in builder",
           "run_ids": adm["selected_run_ids"], "runs": runs}
    b = cjson(doc)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    p = os.path.join(WS75, "evidence", "j3_sensor_lifecycle_%s_%s.json" % (a.mode, stamp))
    write_excl(p, b)
    st = {}
    for rid, d in diag:
        st[d] = st.get(d, 0) + 1
    for d, n in sorted(st.items()):
        print("LC_PATTERN %d x %s" % (n, d))
    d3 = {}
    for e in runs.values():
        for f in e.get("d3_vprod_evidence", {}).get("findings", []):
            d3[f] = d3.get(f, 0) + 1
    for f, n in sorted(d3.items()):
        print("D3 %s runs=%d" % (f, n))
    nv = sum(1 for e in runs.values() for s in e["sensors"].values() if s["status"] == "VERIFIED")
    print("BTIME=%s CLK_TCK=%s VERIFIED_SENSORS=%d" % (bt, tck, nv))
    print("LIFECYCLE_PATH=%s" % p)
    print("LIFECYCLE_SHA256=%s" % sha(b))
    return 0
