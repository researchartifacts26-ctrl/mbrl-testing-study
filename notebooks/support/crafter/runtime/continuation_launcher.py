"""Observational launcher code; does not import JAX, Torch or the subject."""
import subprocess, signal, threading, time, csv
from datetime import datetime, timezone
import uuid


def observe_resources(child, stop_event, sample_path, interval=60):
    fields = ['utc', 'elapsed_seconds', 'child_pid', 'host_load_1min',
              'host_memory_available_bytes', 'host_memory_total_bytes',
              'process_tree_cpu_seconds', 'process_tree_rss_bytes',
              'gpu_samples_json', 'sample_seconds', 'warnings']
    try:
        import psutil
    except ImportError:
        psutil = None
    start = time.monotonic()
    try:
        with sample_path.open('x', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            handle.flush()
            while not stop_event.is_set():
                sample_start = time.monotonic()
                row = {'utc': datetime.now(timezone.utc).isoformat(),
                       'elapsed_seconds': sample_start-start, 'child_pid': child.pid}
                warnings = []
                try:
                    row['host_load_1min'] = os.getloadavg()[0]
                except (AttributeError, OSError):
                    pass
                if psutil is not None:
                    try:
                        memory = psutil.virtual_memory()
                        row.update(host_memory_available_bytes=memory.available,
                                   host_memory_total_bytes=memory.total)
                        parent = psutil.Process(child.pid)
                        cpu_seconds, rss = 0.0, 0
                        for member in [parent] + parent.children(recursive=True):
                            try:
                                usage = member.cpu_times()
                                cpu_seconds += usage.user + usage.system
                                rss += member.memory_info().rss
                            except (psutil.Error, OSError):
                                continue
                        row.update(process_tree_cpu_seconds=cpu_seconds,
                                   process_tree_rss_bytes=rss)
                    except (psutil.Error, OSError) as exc:
                        warnings.append(type(exc).__name__)
                else:
                    warnings.append('psutil_unavailable_no_extra_install')
                try:
                    result = subprocess.run(
                        ['nvidia-smi', '--query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.draw',
                         '--format=csv,noheader,nounits'],
                        capture_output=True, text=True, timeout=5, check=False)
                    if result.returncode == 0:
                        labels = ['index', 'name', 'utilization_percent',
                                  'memory_used_MiB', 'memory_total_MiB', 'power_W']
                        gpu_rows = [dict(zip(labels, [x.strip() for x in values]))
                                    for values in csv.reader(result.stdout.splitlines()) if values]
                        row['gpu_samples_json'] = json.dumps(gpu_rows)
                    else:
                        warnings.append('nvidia_smi_exit_' + str(result.returncode))
                except (OSError, subprocess.TimeoutExpired) as exc:
                    warnings.append(type(exc).__name__)
                row['sample_seconds'] = time.monotonic()-sample_start
                row['warnings'] = ';'.join(warnings)
                writer.writerow(row)
                handle.flush()
                if child.poll() is not None:
                    break
                stop_event.wait(interval)
    except Exception as exc:
        print('Resource observation stopped; campaign execution is unaffected:',
              type(exc).__name__, flush=True)


command = [sys.executable, '-u', str(package_root / 'run_overnight_v2.py'), '--options', str(options_path)]
child_env = os.environ.copy()
child_env['PYTHONUNBUFFERED'] = '1'
child_env['MPLBACKEND'] = 'Agg'
process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, bufsize=1, env=child_env)
observer_stop = threading.Event()
observer = None
if ENABLE_RESOURCE_TELEMETRY and MODE != 'analyze_only':
    try:
        sample_dir = OUTPUT_DIR / 'metadata/resource_samples'
        sample_dir.mkdir(parents=True, exist_ok=True)
        sample_stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        sample_path = sample_dir / (sample_stamp + '_' + uuid.uuid4().hex[:8]
                                   + '_worker_' + str(WORKER_INDEX) + '.csv')
        observer = threading.Thread(target=observe_resources,
            args=(process, observer_stop, sample_path, RESOURCE_SAMPLE_SECONDS), daemon=True)
        observer.start()
        print('Observational resource samples:', sample_path, flush=True)
    except OSError as exc:
        print('Resource observation unavailable; continuing:', type(exc).__name__, flush=True)
try:
    for line in process.stdout:
        print(line, end='', flush=True)
    returncode = process.wait()
except KeyboardInterrupt:
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.terminate()
    print('Stop requested; committed evidence remains available. Rerun to resume.')
    raise
finally:
    observer_stop.set()
    if observer is not None:
        observer.join(timeout=7)
if returncode:
    raise RuntimeError(f'Runner stopped with exit code {returncode}. Read the printed reason and metadata/launch_worker_{WORKER_INDEX}.json; do not change scientific options to bypass a failed gate.')
print('Runner invocation finished. Inspect completion/coverage below before making paper claims.')
