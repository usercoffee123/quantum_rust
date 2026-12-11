import json
from pathlib import Path
import os
import re
import signal
import subprocess
import sys
import threading
import time

output_path, *command = sys.argv[1:]
output = Path(output_path)
start = time.monotonic()
page_pattern = re.compile(r'^"?([^":]+)"?:\s+(\d+)\.', re.M)
lock = threading.Lock()
with output.open("w", buffering=1) as stream:
    def record(**event):
        with lock:
            stream.write(json.dumps(dict(elapsed_s=round(time.monotonic() - start, 3), **event)) + "\n")

    def snapshot():
        stats = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
        pressure = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True)
        percent = int(re.search(r"free percentage: (\d+)%", pressure)[1])
        pages = {key: int(value) for key, value in page_pattern.findall(stats)}
        selected = ("Pages free", "Pages active", "Pages inactive", "Pages speculative",
                    "Pages wired down", "File-backed pages", "Anonymous pages",
                    "Pages purgeable", "Pages occupied by compressor",
                    "Compressions", "Decompressions", "Swapins", "Swapouts")
        sample = {"system_free_percent": percent,
                  "page_size": int(re.search(r"page size of (\d+) bytes", stats)[1]),
                  **{name: pages[name] for name in selected}}
        record(**sample)
        return sample

    baseline = snapshot()
    print(f"Starting with {baseline['system_free_percent']}% system-wide memory free and "
          f"{baseline['Swapouts']} cumulative swap-out pages.", flush=True)
    process = subprocess.Popen(command, start_new_session=True, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT)
    reason = None

    def relay():
        for line in process.stdout:
            print(line, end="", flush=True)
            record(benchmark=line.rstrip())

    reader = threading.Thread(target=relay, daemon=True)
    reader.start()
    critical = 0
    try:
        while process.poll() is None:
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                sample = snapshot()
                swapped_bytes = (sample["Swapouts"] - baseline["Swapouts"]) * sample["page_size"]
                critical = critical + 1 if sample["system_free_percent"] <= 4 else 0
                if swapped_bytes >= (64 << 20) or critical >= 3:
                    reason = f"Memory guard stopped the replay at {swapped_bytes // 2**20} MiB swapped and {sample['system_free_percent']}% free."
                    print(reason, flush=True)
                    break
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        reader.join(timeout=5)
        process.stdout.close()
        snapshot()
        record(exit_code=process.returncode, guard_stop=reason)
    raise SystemExit(process.returncode if process.returncode >= 0 else 128 - process.returncode)
