# c02_observation.py - component 2: observation reading (headers only; payload bytes never read)
import json, struct
from .common import NS


def parse_pcap(b):
    """libpcap -> packet header records. Reads only Ethernet/IPv4/TCP/UDP header fields.
    Application payload is never sliced or stored: only its LENGTH is derived from IP/TCP header lengths."""
    tab = {b"\xd4\xc3\xb2\xa1": ("<", 1000), b"\xa1\xb2\xc3\xd4": (">", 1000),
           b"\x4d\x3c\xb2\xa1": ("<", 1), b"\xa1\xb2\x3c\x4d": (">", 1)}
    e, mul = tab[b[:4]]
    linktype = struct.unpack(e + "I", b[20:24])[0]
    out = []
    off = 24
    while off + 16 <= len(b):
        s, f, cl, ol = struct.unpack(e + "IIII", b[off:off + 16])
        base = off + 16
        off = base + cl
        rec = {"ts": s * NS + f * mul, "src": None, "dst": None, "proto": None, "sp": None, "dp": None,
               "flags": None, "iplen": 0, "l4pay": 0, "ipid": None, "seq": None}
        if linktype == 1 and cl >= 34 and b[base + 12:base + 14] == b"\x08\x00":
            ip = base + 14
            ihl = (b[ip] & 15) * 4
            tot = struct.unpack(">H", b[ip + 2:ip + 4])[0]
            rec["iplen"] = tot
            rec["ipid"] = struct.unpack(">H", b[ip + 4:ip + 6])[0]
            rec["proto"] = b[ip + 9]
            rec["src"] = ".".join(str(x) for x in b[ip + 12:ip + 16])
            rec["dst"] = ".".join(str(x) for x in b[ip + 16:ip + 20])
            l4 = ip + ihl
            if rec["proto"] == 6 and cl >= (l4 - base) + 14:
                rec["sp"], rec["dp"] = struct.unpack(">HH", b[l4:l4 + 4])
                rec["seq"] = struct.unpack(">I", b[l4 + 4:l4 + 8])[0]
                thl = (b[l4 + 12] >> 4) * 4
                rec["flags"] = b[l4 + 13]
                rec["l4pay"] = max(0, tot - ihl - thl)
            elif rec["proto"] == 17 and cl >= (l4 - base) + 8:
                rec["sp"], rec["dp"] = struct.unpack(">HH", b[l4:l4 + 4])
                rec["l4pay"] = max(0, tot - ihl - 8)
        out.append(rec)
    return out


def parse_stream(b):
    """S01 receiver stream: availability evidence only (never a feature)."""
    recs, bad = [], 0
    for ln in b.decode("utf-8", "replace").splitlines():
        try:
            o = json.loads(ln)
            if isinstance(o, dict) and "event_time_ns" in o and "available_at_ns" in o:
                recs.append(o)
            else:
                bad += 1
        except Exception:
            bad += 1
    return recs, bad


def load_run(G, row):
    """read one admitted run: captures (by source member), stream, GT, control metadata."""
    key = row["run_key"]
    rr = json.loads(G.read("zone_C_control/%s/run_record.json" % key, "member_mapping_and_launch_ns(control_only)"))
    tm = json.loads(G.read("zone_A_telemetry/%s/telemetry_meta.json" % key, "capture_file_list"))
    origin = {}
    for m in rr["member_mapping"]:
        if m["zone"] == "A":
            origin[m["release_path"].split("/")[-1]] = m["source_member"].split("/")[-1]
    caps = {}
    for c in tm["captures"]:
        b = G.read("zone_A_telemetry/%s/%s" % (key, c["file"]), "observation")
        caps[origin[c["file"]]] = {"release_file": c["file"], "sha256": G.man["zone_A_telemetry/%s/%s" % (key, c["file"])],
                                   "packets": parse_pcap(b)}
    streams = {}
    for s in tm.get("streams", []):
        recs, bad = parse_stream(G.read("zone_A_telemetry/%s/%s" % (key, s["file"]), "availability_evidence_only"))
        streams[origin.get(s["file"], s["file"])] = {"records": recs, "non_json": bad}
    gt = [json.loads(x) for x in G.read("zone_B_ground_truth/%s/ground_truth.jsonl" % key, "labels_only").decode().splitlines() if x.strip()]
    ti = rr.get("temporal_inventory_j1", {})
    return {"run_id": row["run_id"], "run_key": key, "configuration": row["configuration"], "scenario": row.get("scenario"),
            "captures": caps, "streams": streams, "gt": gt, "launch_ns": ti.get("launch_ns"),
            "source_archive_dir": rr.get("source_archive_dir")}
