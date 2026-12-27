"""A bounded heartbeat reports liveness separately from advancing work."""
from __future__ import annotations
import os
import platform
import threading
import time
from pathlib import Path
from .io import write_json


def hardware_info():
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "cpu_count": os.cpu_count(), "pid": os.getpid()}
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.cuda.is_available(),
                    torch_threads=torch.get_num_threads(), precision="float32")
        if torch.cuda.is_available():
            info["device"] = torch.cuda.get_device_name()
            info["device_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
    except ImportError:
        info["torch"] = None
    return info


def memory_snapshot():
    """Cheap observed process/allocator memory, separate from hardware identity."""
    result = {"process_rss_bytes": None, "process_peak_rss_bytes": None,
              "cuda_allocated_bytes": None, "cuda_reserved_bytes": None,
              "cuda_peak_allocated_bytes": None,
              "scope": "Current process and Torch CUDA allocator; peaks cover this runtime's lifetime, not an isolated phase or a campaign forecast"}
    try:
        status = Path("/proc/self/status").read_text()
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                result["process_rss_bytes"] = int(line.split()[1]) * 1024
            elif line.startswith("VmHWM:"):
                result["process_peak_rss_bytes"] = int(line.split()[1]) * 1024
    except (OSError, ValueError) as exc:
        result["process_memory_unavailable_reason"] = str(exc)
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            result.update(cuda_allocated_bytes=int(torch.cuda.memory_allocated()),
                          cuda_reserved_bytes=int(torch.cuda.memory_reserved()),
                          cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()))
        else:
            result["cuda_memory_unavailable_reason"] = "CUDA unavailable or not initialized; no CUDA context created for this measurement"
    except ImportError:
        result["cuda_memory_unavailable_reason"] = "Torch is not imported/available"
    return result


class Progress:
    def __init__(self, path, seconds=30):
        self.path = Path(path)
        self.seconds = min(60, max(5, float(seconds)))
        self.start = time.monotonic()
        self.state = {"task": "muzero_lunarlander", "phase": "starting", "completed_steps": 0,
                      "completed_episodes": 0, "completed_updates": 0, "last_durable_commit": None}
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None

    def __call__(self, *args, **kwargs):
        if args and isinstance(args[0], dict):
            kwargs.update(args[0])
        elif args:
            kwargs["phase"] = str(args[0])
        for old,new in (("step","completed_steps"),("episode","completed_episodes"),
                        ("update","completed_updates"),("updates","completed_updates"),
                        ("durable_commit","last_durable_commit")):
            if old in kwargs and new not in kwargs:
                kwargs[new] = kwargs[old]
        with self.lock:
            self.state.update(kwargs)

    def emit(self):
        with self.lock:
            data = dict(self.state)
        data.update(heartbeat_at=time.time(), elapsed_seconds=time.monotonic()-self.start)
        fields = [f"{k}={data[k]}" for k in ("task", "phase", "framework", "condition", "tester_rep", "training_block", "physical_execution", "completed_steps", "completed_episodes", "completed_updates", "last_durable_commit", "reused") if k in data]
        print(time.strftime("[%Y-%m-%dT%H:%M:%SZ]", time.gmtime()), "alive |", " | ".join(fields), f"| elapsed={data['elapsed_seconds']:.1f}s", flush=True)
        try:
            write_json(self.path, data)
        except OSError as exc:
            print(f"Status write delayed: {exc}; committed evidence remains authoritative", flush=True)

    def _loop(self):
        while not self.stop_event.wait(self.seconds):
            self.emit()

    def __enter__(self):
        self.emit()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2)
        if exc and exc[0] is not None:
            with self.lock:
                prior_phase = self.state.get("phase")
            self(phase="interrupted" if issubclass(exc[0], (KeyboardInterrupt, SystemExit)) else "stopped_with_error",
                 stopped_during_phase=prior_phase, error_type=exc[0].__name__, error_message=str(exc[1]))
        self.emit()

