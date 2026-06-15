"""
Filter ASR compare output: per-segment firered vs qwen3-api comparison,
copy segment audio + qwen3-api text if match >= threshold.
Multi-threaded for I/O efficiency.

All paths and settings are read from config.yaml (and config.local.yaml if present).
"""
import os
import sys
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from asr_compare_lib.config import get_config
from asr_compare_lib.normalization import normalize_text_mfa
from asr_compare_lib.comparison import has_english, levenshtein

# Deferred config — loaded on first access to avoid crashes on import
_config = None


def _get_cfg():
    global _config
    if _config is None:
        _config = get_config()
    return _config


def _get_base():
    return _get_cfg()["paths"]["output_dir"]


def _get_result():
    return _get_cfg()["paths"]["filter_result_dir"]


def _get_result_fail():
    return _get_cfg()["paths"]["filter_fail_dir"]


def _get_log_file():
    return _get_cfg()["paths"]["filter_log_file"]


def _get_threshold():
    return _get_cfg().get("compare", {}).get("match_threshold", 90.0)


def _get_workers():
    return _get_cfg().get("filter", {}).get("workers", 16)

_log_lock = Lock()


def log(msg: str):
    with _log_lock:
        print(msg, flush=True)
        with open(_get_log_file(), "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def compare_one(fire_path: str, qwen_path: str) -> float:
    with open(fire_path, "r", encoding="utf-8") as f:
        text_a = f.read().strip()
    with open(qwen_path, "r", encoding="utf-8") as f:
        text_b = f.read().strip()

    norm_a = normalize_text_mfa(text_a)
    norm_b = normalize_text_mfa(text_b)

    if has_english(norm_a) or has_english(norm_b):
        return 0.0
    if not norm_a and not norm_b:
        return 0.0
    if not norm_a or not norm_b:
        return 0.0

    dist = levenshtein(norm_a, norm_b)
    max_len = max(len(norm_a), len(norm_b))
    diff = round((dist / max_len) * 100, 1)
    return round(100.0 - diff, 1)


def process_one_audio_folder(audio_name: str) -> dict:
    """Process a single audio folder. Called by thread pool."""
    audio_path = os.path.join(_get_base(), audio_name)
    segments_dir = os.path.join(audio_path, "segments")
    txt_dir = os.path.join(segments_dir, "txt")

    result = {"audio_name": audio_name, "total": 0, "passed": 0,
              "wav_pass": 0, "txt_pass": 0, "wav_fail": 0, "txt_fail": 0}

    if not os.path.isdir(txt_dir):
        return result

    txt_files = os.listdir(txt_dir)
    fire_map = {}
    qwen_map = {}
    for f in txt_files:
        if f.endswith("_firered.txt"):
            fire_map[f[:-len("_firered.txt")]] = f
        elif f.endswith("_qwen3-api.txt"):
            qwen_map[f[:-len("_qwen3-api.txt")]] = f

    common = sorted(set(fire_map) & set(qwen_map))
    result["total"] = len(common)
    if not common:
        return result

    dest_pass_wav = None
    dest_fail_wav = None

    for base in common:
        fire_path = os.path.join(txt_dir, fire_map[base])
        qwen_path = os.path.join(txt_dir, qwen_map[base])
        match = compare_one(fire_path, qwen_path)
        passed = match >= _get_threshold()

        if passed:
            result["passed"] += 1
            if dest_pass_wav is None:
                dest_pass_wav = os.path.join(_get_result(), audio_name)
                dest_pass_txt = os.path.join(dest_pass_wav, "txt")
                os.makedirs(dest_pass_txt, exist_ok=True)
            dest_wav = dest_pass_wav
            dest_txt = dest_pass_txt
        else:
            if dest_fail_wav is None:
                dest_fail_wav = os.path.join(_get_result_fail(), audio_name)
                dest_fail_txt = os.path.join(dest_fail_wav, "txt")
                os.makedirs(dest_fail_txt, exist_ok=True)
            dest_wav = dest_fail_wav
            dest_txt = dest_fail_txt

        seg_wav = os.path.join(segments_dir, f"{base}.wav")
        if os.path.isfile(seg_wav):
            shutil.copy2(seg_wav, dest_wav)
            if passed:
                result["wav_pass"] += 1
            else:
                result["wav_fail"] += 1
        if os.path.isfile(qwen_path):
            shutil.copy2(qwen_path, dest_txt)
            if passed:
                result["txt_pass"] += 1
            else:
                result["txt_fail"] += 1

    return result


def process_worker(worker_name: str, worker_index: int, total_workers: int):
    """Process all audio folders in one worker using thread pool."""
    worker_path = os.path.join(_get_base(), worker_name)
    audio_folders = sorted(d for d in os.listdir(worker_path)
                           if os.path.isdir(os.path.join(worker_path, d)))
    n = len(audio_folders)
    t0 = time.time()

    log(f"\n[{worker_index}/{total_workers}] {worker_name}  ({n} folders, {_get_workers()} threads)")
    log("-" * 50)

    total_segs = 0
    total_passed = 0
    total_wav = 0
    total_txt = 0
    completed = 0

    with ThreadPoolExecutor(max_workers=_get_workers()) as pool:
        futures = {pool.submit(process_one_audio_folder, name): name for name in audio_folders}

        for future in as_completed(futures):
            completed += 1
            res = future.result()
            total_segs += res["total"]
            total_passed += res["passed"]
            total_wav += res["wav_pass"] + res["wav_fail"]
            total_txt += res["txt_pass"] + res["txt_fail"]

            # Log per folder (batched: only log every 10th or if notable)
            if completed % 50 == 0 or completed == n:
                elapsed = time.time() - t0
                rate = completed / elapsed if elapsed > 0 else 0
                log(f"  [{completed}/{n}] segs={total_segs} passed={total_passed} "
                    f"wav={total_wav} txt={total_txt} | {rate:.1f} folders/s")

    w_elapsed = time.time() - t0
    log(f"  => {worker_name}: {total_passed}/{total_segs} segments passed "
        f"({w_elapsed:.0f}s, {n/w_elapsed:.1f} folders/s)")
    return total_segs, total_passed, total_wav, total_txt


def main():
    os.makedirs(_get_result(), exist_ok=True)
    os.makedirs(_get_result_fail(), exist_ok=True)
    with open(_get_log_file(), "w", encoding="utf-8") as f:
        f.write(f"ASR Compare Filter | Per-Segment | {_get_workers()} threads | threshold={_get_threshold()}%\n")

    workers = sorted(d for d in os.listdir(_get_base())
                     if d.startswith("worker_") and os.path.isdir(os.path.join(_get_base(), d)))

    log(f"Found {len(workers)} workers, using {_get_workers()} threads per worker")

    global_start = time.time()
    grand_segs = grand_pass = grand_wav = grand_txt = 0

    for wi, worker in enumerate(workers):
        segs, passed, wav, txt = process_worker(worker, wi + 1, len(workers))
        grand_segs += segs
        grand_pass += passed
        grand_wav += wav
        grand_txt += txt

    total_elapsed = time.time() - global_start
    log("\n" + "=" * 60)
    log("FINAL SUMMARY")
    log("=" * 60)
    log(f"  Total segments checked  : {grand_segs}")
    log(f"  Segments passed (>={_get_threshold()}%) : {grand_pass}")
    log(f"  Segments failed         : {grand_segs - grand_pass}")
    log(f"  Pass rate               : {grand_pass/grand_segs*100:.1f}%" if grand_segs > 0 else "  Pass rate               : N/A")
    log(f"  WAV files copied        : {grand_wav}")
    log(f"  TXT files copied        : {grand_txt}")
    log(f"  Total time              : {total_elapsed:.0f}s")
    log(f"  Rate                    : {grand_segs/total_elapsed:.0f} segs/s" if total_elapsed > 0 else "  Rate                    : N/A")
    log(f"  Log                     : {_get_log_file()}")
    log(f"  Result                  : {_get_result()}")


if __name__ == "__main__":
    main()
