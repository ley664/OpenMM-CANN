"""Report Linux process resources and whole-device Ascend/NVIDIA metrics."""
import csv
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from threading import Event, Lock, Thread
from contextlib import contextmanager
from time import monotonic, process_time


@contextmanager
def run_report(path):
    lock = Lock()
    with path.open("x", encoding="utf-8") as stream:
        def write(message):
            with lock:
                print(message, file=stream, flush=True)
                print(message, flush=True)

        try:
            yield write
        except KeyboardInterrupt:
            write("Run interrupted by Ctrl+C")
            raise


def card_metrics(tool):
    if not tool:
        return {}
    if Path(tool).name == "npu-smi":
        command = [tool, "info"]
    else:
        command = [tool, "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                   "--format=csv,noheader,nounits"]
    output = subprocess.run(command, capture_output=True, text=True, timeout=4, check=True).stdout
    metrics = {}
    if command[1] == "info":
        for line in output.splitlines():
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) != 3 or not re.fullmatch(r"[0-9A-Fa-f:.]+", cells[1]):
                continue
            # Chip rows end in AICore, host memory usage and HBM usage.
            match = re.fullmatch(r"(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)", cells[2])
            if match:
                chip = cells[0].split()[-1]  # Phy-ID
                util, used, total = map(int, match.groups())
                metrics[f"NPU {chip} AICore (%)"] = util
                metrics[f"NPU {chip} HBM (MiB of {total})"] = used
    else:
        for idx, util, used, total in csv.reader(output.splitlines(), skipinitialspace=True):
            if util.isdigit():
                metrics[f"GPU {idx} utilization (%)"] = int(util)
            if used.isdigit() and total.isdigit():
                metrics[f"GPU {idx} VRAM (MiB of {total})"] = int(used)
    return metrics


class ResourceMonitor:
    def __init__(self, platform_name, interval=5, emit=print):
        self.emit = emit
        self.interval = interval
        self.stop = Event()
        tools = {"CUDA": ("nvidia-smi",), "CANN": ("npu-smi",)}
        candidates = tools.get(platform_name, ("nvidia-smi", "npu-smi"))
        self.tools = [path for name in candidates if (path := shutil.which(name))]
        self.sums = defaultdict(float)
        self.counts = defaultdict(int)
        self.thread = Thread(target=self.run, daemon=True)

    def __enter__(self):
        self.started = self.last_wall = monotonic()
        self.cpu_start = self.last_cpu = process_time()
        self.thread.start()
        return self

    def sample(self):
        metrics = {}
        try:
            status = Path("/proc/self/status").read_text()
            rss = re.search(r"^VmRSS:\s+(\d+)", status, re.MULTILINE)
            if rss:
                metrics["Process RAM RSS (MiB)"] = int(rss[1]) / 1024
        except OSError:
            pass
        cards = {}
        for tool in self.tools:
            try:
                cards.update(card_metrics(tool))
            except (OSError, subprocess.SubprocessError, ValueError):
                continue
        metrics.update(cards)
        for label, value in metrics.items():
            self.sums[label] += value
            self.counts[label] += 1
        return metrics, bool(cards)

    def report(self, prefix, cpu, metrics, have_cards):
        fields = [f"Process CPU (%, 100=1 core): {cpu:.1f}"]
        fields.extend(f"{name}: {value:.1f}" for name, value in metrics.items())
        if "Process RAM RSS (MiB)" not in metrics:
            fields.append("Process RAM RSS: N/A")
        if not have_cards:
            fields.append("Card utilization / VRAM: N/A")
        self.emit(prefix + " | " + " | ".join(fields))

    def run(self):
        while not self.stop.is_set():
            tick = monotonic()
            metrics, cards = self.sample()
            now, cpu = monotonic(), process_time()
            usage = 100 * (cpu - self.last_cpu) / max(now - self.last_wall, 1e-9)
            self.last_wall, self.last_cpu = now, cpu
            self.report("Resources", usage, metrics, cards)
            self.stop.wait(max(0, self.interval - (monotonic() - tick)))

    def __exit__(self, exc_type, exc_value, traceback):
        elapsed = monotonic() - self.started
        cpu = 100 * (process_time() - self.cpu_start) / max(elapsed, 1e-9)
        self.stop.set()
        self.thread.join()
        averages = {name: total / self.counts[name] for name, total in self.sums.items()}
        self.report("Average resources", cpu, averages,
                    any(name.startswith(("GPU ", "NPU ")) for name in averages))

@contextmanager
def timed_stage(timings, stage):
    start = monotonic()
    try:
        yield
    finally:
        timings[stage] += monotonic() - start
