"""Run:  python evaluate.py vector   then   python evaluate.py hybrid
Fill the correct and made_up columns by hand, then:  python evaluate.py report results_vector.csv"""
import csv
import importlib
import sys
import threading
import time

try:
    psutil = importlib.import_module("psutil")
except ImportError:
    psutil = None


def memory_mb():
    """RAM of this script plus all Ollama processes (if psutil is available)."""
    if psutil is not None:
        total = psutil.Process().memory_info().rss
        for p in psutil.process_iter(["name", "memory_info"]):
            name = (p.info["name"] or "").lower()
            if ("ollama" in name or "llama-server" in name) and p.info["memory_info"]:
                total += p.info["memory_info"].rss
        return total / 1024 ** 2

    # Minimal standard-library fallback for systems where psutil is not installed.
    if sys.platform.startswith("win"):
        import ctypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if ctypes.windll.psapi.GetProcessMemoryInfo(-1, ctypes.byref(counters), counters.cb):
            return counters.WorkingSetSize / 1024 ** 2
        return 0.0

    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; other Unix-like systems generally report kilobytes.
        return usage / (1024 ** 2 if sys.platform == "darwin" else 1024)
    except (ImportError, AttributeError):
        return 0.0


def run(mode):
    from rag import Assistant
    with open("questions.csv", encoding="utf-8-sig") as f:
        questions = [q for q in csv.DictReader(f) if q["question"].strip()]
    if not questions:
        sys.exit("Write your questions in questions.csv first.")
    assistant = Assistant()
    assistant.ask("warm up", mode)  # so model loading does not distort the timing

    peak, done = [memory_mb()], threading.Event()

    def watch():
        while not done.wait(0.5):
            peak[0] = max(peak[0], memory_mb())

    watcher = threading.Thread(target=watch)
    watcher.start()
    rows = []
    for q in questions:
        start = time.time()
        answer, passages = assistant.ask(q["question"], mode)
        rows.append({**q, "answer": answer,
                     "pages_used": " ".join(str(p["page"]) for p in passages),
                     "seconds": round(time.time() - start, 2),
                     "correct": "", "made_up": ""})
        print(q["id"], rows[-1]["seconds"], "s")
    done.set()
    watcher.join()

    with open(f"results_{mode}.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Average time: {sum(r['seconds'] for r in rows) / len(rows):.2f} s")
    print(f"Peak memory (approx): {peak[0]:.0f} MB")


def report(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if any(r[c].strip() not in ("0", "1") for r in rows for c in ("correct", "made_up")):
        sys.exit("Put 1 or 0 in every correct and made_up cell.")
    for kind in sorted({r["type"] for r in rows}) + ["all"]:
        group = [r for r in rows if kind in (r["type"], "all")]
        right = sum(int(r["correct"]) for r in group)
        fake = sum(int(r["made_up"]) for r in group)
        print(f"{kind:8} accuracy {right}/{len(group)}   made up {fake}/{len(group)}")
    print(f"Average time: {sum(float(r['seconds']) for r in rows) / len(rows):.2f} s")


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"] and len(sys.argv) == 3:
        report(sys.argv[2])
    elif sys.argv[1:] in (["vector"], ["hybrid"]):
        run(sys.argv[1])
    else:
        print(__doc__)
