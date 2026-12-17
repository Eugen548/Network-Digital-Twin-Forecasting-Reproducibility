"""OS-level, unprivileged, kernel-enforced sandbox for the RF worker (stdlib + ctypes only, x86_64 Linux).
Layers (each independently switchable so each can be attributed by tests):
  - PR_SET_NO_NEW_PRIVS
  - Landlock (filesystem allowlist, read-only; TCP bind/connect handled with no allow rule when the kernel ABI >= 4)
  - seccomp-bpf (denies socket creation of any family, connect/bind/listen/accept, send*, execve/execveat, fork/vfork, clone without CLONE_THREAD,
    clone3 (ENOSYS), ptrace, mount/umount/pivot_root/chroot/unshare/setns, bpf, perf_event_open, io_uring, kexec/module, keyctl, process_vm_*, open_by_handle_at)
  - rlimits (CPU, AS, FSIZE=0, CORE=0, NOFILE)
No sysctl, AppArmor, firewall, capability or service is touched; only the calling process restricts itself. Irreversible for the process.
"""
import os, sys, ctypes, struct, resource, errno, platform

NR = {"socket": 41, "connect": 42, "accept": 43, "sendto": 44, "sendmsg": 46, "bind": 49, "listen": 50, "socketpair": 53, "fork": 57, "vfork": 58, "execve": 59,
      "ptrace": 101, "pivot_root": 155, "chroot": 161, "mount": 165, "umount2": 166, "init_module": 175, "delete_module": 176, "add_key": 248, "request_key": 249,
      "keyctl": 250, "kexec_load": 246, "perf_event_open": 298, "unshare": 272, "setns": 308, "accept4": 288, "open_by_handle_at": 304, "process_vm_readv": 310,
      "process_vm_writev": 311, "sendmmsg": 307, "finit_module": 313, "bpf": 321, "execveat": 322, "io_uring_setup": 425, "io_uring_enter": 426,
      "io_uring_register": 427, "kexec_file_load": 320}
NR_CLONE = 56
NR_CLONE3 = 435
AUDIT_ARCH_X86_64 = 0xC000003E
SECCOMP_RET_ALLOW = 0x7FFF0000
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_KILL_PROCESS = 0x80000000
PR_SET_NO_NEW_PRIVS = 38
PR_GET_NO_NEW_PRIVS = 39
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2
CLONE_THREAD = 0x10000
LL_SYS = {"create": 444, "add": 445, "restrict": 446}
LL_FS = {"EXECUTE": 1 << 0, "WRITE_FILE": 1 << 1, "READ_FILE": 1 << 2, "READ_DIR": 1 << 3, "REMOVE_DIR": 1 << 4, "REMOVE_FILE": 1 << 5, "MAKE_CHAR": 1 << 6,
         "MAKE_DIR": 1 << 7, "MAKE_REG": 1 << 8, "MAKE_SOCK": 1 << 9, "MAKE_FIFO": 1 << 10, "MAKE_BLOCK": 1 << 11, "MAKE_SYM": 1 << 12, "REFER": 1 << 13,
         "TRUNCATE": 1 << 14, "IOCTL_DEV": 1 << 15}
LL_NET_BIND_TCP = 1 << 0
LL_NET_CONNECT_TCP = 1 << 1
LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
LANDLOCK_RULE_PATH_BENEATH = 1

_libc = None
def libc():
    global _libc
    if _libc is None: _libc = ctypes.CDLL(None, use_errno=True)
    return _libc

def landlock_abi():
    """Harmless version query: returns ABI int (>=1) or negative errno."""
    v = libc().syscall(LL_SYS["create"], None, 0, LANDLOCK_CREATE_RULESET_VERSION)
    return v if v >= 0 else -ctypes.get_errno()

def fs_mask_for_abi(abi):
    names = ["EXECUTE", "WRITE_FILE", "READ_FILE", "READ_DIR", "REMOVE_DIR", "REMOVE_FILE", "MAKE_CHAR", "MAKE_DIR", "MAKE_REG", "MAKE_SOCK", "MAKE_FIFO", "MAKE_BLOCK", "MAKE_SYM"]
    if abi >= 2: names.append("REFER")
    if abi >= 3: names.append("TRUNCATE")
    if abi >= 5: names.append("IOCTL_DEV")
    m = 0
    for n in names: m |= LL_FS[n]
    return m

class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]

class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

def apply_landlock(read_paths, abi, handle_net=True):
    """Handle ALL fs rights known for the ABI; grant only READ_FILE|READ_DIR beneath read_paths (files: READ_FILE only). Everything else denied. TCP bind/connect handled (no rule) if abi>=4."""
    handled_fs = fs_mask_for_abi(abi)
    handled_net = (LL_NET_BIND_TCP | LL_NET_CONNECT_TCP) if (handle_net and abi >= 4) else 0
    attr = _RulesetAttr(handled_fs, handled_net)
    size = 16 if abi >= 4 else 8
    fd = libc().syscall(LL_SYS["create"], ctypes.byref(attr), size, 0)
    if fd < 0: raise OSError(ctypes.get_errno(), "landlock_create_ruleset")
    try:
        for p in read_paths:
            pfd = os.open(p, os.O_PATH | os.O_CLOEXEC)
            try:
                isdir = os.path.isdir(p)
                acc = (LL_FS["READ_FILE"] | LL_FS["READ_DIR"]) if isdir else LL_FS["READ_FILE"]
                rule = _PathBeneath(acc & handled_fs, pfd)
                if libc().syscall(LL_SYS["add"], fd, LANDLOCK_RULE_PATH_BENEATH, ctypes.byref(rule), 0) != 0:
                    raise OSError(ctypes.get_errno(), "landlock_add_rule " + p)
            finally:
                os.close(pfd)
        if libc().prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0: raise OSError(ctypes.get_errno(), "no_new_privs")
        if libc().syscall(LL_SYS["restrict"], fd, 0) != 0: raise OSError(ctypes.get_errno(), "landlock_restrict_self")
    finally:
        os.close(fd)
    return {"abi": abi, "handled_fs": handled_fs, "handled_net": handled_net, "read_paths": list(read_paths)}

def _bpf(code, jt, jf, k): return struct.pack("HBBI", code, jt, jf, k)
BPF_LD_W_ABS = 0x20
BPF_JEQ_K = 0x15
BPF_JSET_K = 0x45
BPF_RET_K = 0x06

def build_seccomp_program(errno_code=errno.EPERM):
    deny = SECCOMP_RET_ERRNO | errno_code
    ins = []
    # arch check: wrong arch -> kill
    ins.append(_bpf(BPF_LD_W_ABS, 0, 0, 4))
    ins.append(_bpf(BPF_JEQ_K, 1, 0, AUDIT_ARCH_X86_64))
    ins.append(_bpf(BPF_RET_K, 0, 0, SECCOMP_RET_KILL_PROCESS))
    ins.append(_bpf(BPF_LD_W_ABS, 0, 0, 0))              # nr
    for name, nr in sorted(NR.items(), key=lambda kv: kv[1]):
        ins.append(_bpf(BPF_JEQ_K, 0, 1, nr)); ins.append(_bpf(BPF_RET_K, 0, 0, deny))
    # clone3 -> ENOSYS (libc falls back to clone)
    ins.append(_bpf(BPF_JEQ_K, 0, 1, NR_CLONE3)); ins.append(_bpf(BPF_RET_K, 0, 0, SECCOMP_RET_ERRNO | errno.ENOSYS))
    # clone: allow only with CLONE_THREAD (threads), deny process creation
    ins.append(_bpf(BPF_JEQ_K, 0, 4, NR_CLONE))
    ins.append(_bpf(BPF_LD_W_ABS, 0, 0, 16))              # args[0] low 32 bits = flags
    ins.append(_bpf(BPF_JSET_K, 0, 1, CLONE_THREAD))      # if flags & CLONE_THREAD -> next (allow) else fallthrough to deny
    ins.append(_bpf(BPF_RET_K, 0, 0, SECCOMP_RET_ALLOW))
    ins.append(_bpf(BPF_RET_K, 0, 0, deny))
    ins.append(_bpf(BPF_RET_K, 0, 0, SECCOMP_RET_ALLOW))
    return b"".join(ins), len(ins)

class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

def apply_seccomp():
    if platform.machine() != "x86_64": raise OSError(errno.ENOSYS, "seccomp program is x86_64 only")
    prog, n = build_seccomp_program()
    buf = ctypes.create_string_buffer(prog, len(prog))
    fprog = _SockFprog(n, ctypes.cast(buf, ctypes.c_void_p))
    if libc().prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0: raise OSError(ctypes.get_errno(), "no_new_privs")
    if libc().prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(fprog), 0, 0) != 0: raise OSError(ctypes.get_errno(), "seccomp")
    return {"instructions": n, "denied_syscalls": sorted(NR), "clone": "thread-only", "clone3": "ENOSYS"}

def apply_rlimits(cpu_s=600, as_bytes=6 << 30, nofile=64):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (as_bytes, as_bytes))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    resource.setrlimit(resource.RLIMIT_NOFILE, (nofile, nofile))
    return {"cpu_s": cpu_s, "as_bytes": as_bytes, "fsize": 0, "core": 0, "nofile": nofile}

def apply_all(read_paths, layers=("landlock", "seccomp", "rlimits"), cpu_s=600, force_abi=None):
    """Apply selected layers in the calling process. Order: rlimits, landlock, seccomp. Returns a report dict; raises on any failure of a requested layer (no silent downgrade)."""
    rep = {"layers_requested": list(layers), "pid": os.getpid()}
    if "rlimits" in layers: rep["rlimits"] = apply_rlimits(cpu_s=cpu_s)
    if "landlock" in layers:
        abi = landlock_abi()
        if force_abi is not None and abi >= 1: abi = min(abi, int(force_abi))
        if abi < 1: raise OSError(-abi if abi < 0 else errno.ENOSYS, "landlock unavailable (abi=%s)" % abi)
        rep["landlock"] = apply_landlock(read_paths, abi)
    if "seccomp" in layers: rep["seccomp"] = apply_seccomp()
    return rep

def proc_status(pid="self"):
    d = {}
    with open("/proc/%s/status" % pid) as f:
        for l in f:
            if ":" in l:
                k, v = l.split(":", 1); d[k.strip()] = v.strip()
    return d
