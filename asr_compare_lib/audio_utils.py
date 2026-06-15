"""
Audio utilities: VAD, format conversion, segment extraction.
"""
import os
import json
import threading
import subprocess
import uuid

import numpy as np
import soundfile as sf


def get_audio_duration(audio_path: str, ffprobe: str = "ffprobe") -> float:
    """Get audio duration in seconds via ffprobe."""
    try:
        result = subprocess.run(
            [ffprobe, "-v", "quiet", "-print_format", "json", "-show_format", audio_path],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        )
        info = json.loads(result.stdout)
        return float(info.get("format", {}).get("duration", 0))
    except Exception:
        return 0


def convert_to_pcm_wav(input_path: str, output_path: str,
                       ffmpeg: str = "ffmpeg") -> None:
    """Convert any audio to 16kHz mono s16le WAV via ffmpeg."""
    subprocess.run(
        [ffmpeg, "-y", "-i", input_path, "-ar", "16000", "-ac", "1",
         "-sample_fmt", "s16", output_path],
        capture_output=True, check=True,
    )


def convert_to_wav_keep_rate(input_path: str, output_path: str,
                              ffmpeg: str = "ffmpeg") -> None:
    """Convert to mono s16le WAV keeping original sample rate."""
    subprocess.run(
        [ffmpeg, "-y", "-i", input_path, "-ac", "1",
         "-sample_fmt", "s16", output_path],
        capture_output=True, check=True,
    )


# Formats that soundfile (libsndfile) cannot decode
_SF_UNSUPPORTED = {'.aac', '.mp3', '.m4a', '.wma', '.opus', '.wv'}


def _get_temp_dir(temp_dir: str = None) -> str:
    """Get local writable temp directory, creating it if needed."""
    if temp_dir:
        d = temp_dir
    else:
        from .config import get_config
        d = get_config().get("paths", {}).get("temp_dir", ".temp")
    os.makedirs(d, exist_ok=True)
    return d


def ensure_pcm_wav(audio_path: str, ffmpeg: str = "ffmpeg",
                   temp_dir: str = None) -> str:
    """Ensure audio is 16kHz mono s16le WAV. Converts via ffmpeg if needed.

    Returns path to a valid PCM WAV (may be the original or a temp file).
    """
    if temp_dir is None:
        temp_dir = _get_temp_dir()
    ext = os.path.splitext(audio_path)[1].lower()
    if ext in _SF_UNSUPPORTED:
        out_path = os.path.join(temp_dir, f"{uuid.uuid4().hex[:8]}.wav")
        convert_to_pcm_wav(audio_path, out_path, ffmpeg)
        return out_path

    # Check if already correct format
    try:
        info = sf.info(audio_path)
        if info.samplerate == 16000 and info.channels == 1 and info.subtype == "PCM_16":
            return audio_path
    except Exception:
        pass

    # Convert
    out_path = os.path.join(temp_dir, f"{uuid.uuid4().hex[:8]}.wav")
    convert_to_pcm_wav(audio_path, out_path, ffmpeg)
    return out_path


def ensure_wav_original_rate(audio_path: str, ffmpeg: str = "ffmpeg",
                              temp_dir: str = None) -> str:
    """Ensure audio is readable mono WAV keeping the original sample rate.

    Only converts format (mp3/m4a → wav) and to mono. Sample rate is untouched.
    Returns path to a valid WAV (may be original or a temp file).
    """
    if temp_dir is None:
        temp_dir = _get_temp_dir()
    ext = os.path.splitext(audio_path)[1].lower()
    if ext in _SF_UNSUPPORTED:
        out_path = os.path.join(temp_dir, f"{uuid.uuid4().hex[:8]}.wav")
        convert_to_wav_keep_rate(audio_path, out_path, ffmpeg)
        return out_path

    # Already WAV — check if it's readable as-is
    try:
        info = sf.info(audio_path)
        if info.channels == 1 and "PCM" in str(info.subtype):
            return audio_path
    except Exception:
        pass

    # Convert to preserve sample rate
    out_path = os.path.join(temp_dir, f"{uuid.uuid4().hex[:8]}.wav")
    convert_to_wav_keep_rate(audio_path, out_path, ffmpeg)
    return out_path


# ---------------------------------------------------------------------------
# VAD (Voice Activity Detection)
# ---------------------------------------------------------------------------
_silero_model = None
_silero_lock = threading.Lock()


def _load_silero_vad_local(model_dir: str = None):
    """Load Silero VAD ONNX model from a local directory.

    Uses OnnxWrapper from silero_vad package. The model file (silero_vad.onnx)
    is loaded from the given directory instead of the pip package's data dir.
    """
    global _silero_model
    if _silero_model is not None:
        return _silero_model

    with _silero_lock:
        if _silero_model is not None:
            return _silero_model

        from silero_vad.utils_vad import OnnxWrapper

        if model_dir is None:
            from .config import get_config
            model_dir = get_config().get("paths", {}).get("silero_model_dir", "models/silero_vad")

        model_path = os.path.join(model_dir, "silero_vad.onnx")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Silero VAD model not found at {model_path}. "
                "Place silero_vad.onnx in models/silero_vad/"
            )
        _silero_model = OnnxWrapper(model_path, force_onnx_cpu=True)
        return _silero_model


def run_vad_silero(audio_path: str, model_dir: str = None,
                   threshold: float = 0.5,
                   min_speech_duration_ms: int = 250,
                   min_silence_duration_ms: int = 100,
                   speech_pad_ms: int = 30) -> list:
    """Run Silero VAD and return speech segments as [(start_ms, end_ms), ...].

    Parameters (all optional, with defaults suitable for clean studio speech):
      - threshold: speech probability threshold
      - min_speech_duration_ms: minimum speech segment
      - min_silence_duration_ms: minimum silence gap
      - speech_pad_ms: padding around speech boundaries
    """
    import torch
    from silero_vad import get_speech_timestamps

    model = _load_silero_vad_local(model_dir)

    audio_np, sr = sf.read(audio_path, dtype="float32")
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1)

    # Resample to 16kHz if needed
    if sr != 16000:
        import tempfile
        tf = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tf.close()
        try:
            convert_to_pcm_wav(audio_path, tf.name)
            audio_np, _sr = sf.read(tf.name, dtype="float32")
            if audio_np.ndim > 1:
                audio_np = audio_np.mean(axis=1)
            sr = _sr
        finally:
            try:
                os.unlink(tf.name)
            except OSError:
                pass

    wav = torch.from_numpy(audio_np)
    segments = get_speech_timestamps(
        wav, model,
        threshold=threshold,
        sampling_rate=16000,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        speech_pad_ms=speech_pad_ms,
        return_seconds=False,
    )

    return [(int(s["start"] * 1000 / 16000), int(s["end"] * 1000 / 16000))
            for s in segments]


# ---------------------------------------------------------------------------
# Segment chunking
# ---------------------------------------------------------------------------
def chunk_vad_segments(vad_segments: list, min_s: float = 9.0,
                       max_s: float = 16.0,
                       pause_cap_ms: int = 1000) -> list:
    """Group VAD speech segments into chunks of at most max_s pure speech.

    Segments are accumulated in chronological order until the total speech
    duration reaches max_s, then a new chunk starts.  Gaps (silences) are
    ignored during grouping — the pipeline inserts a short pause (≤ pause_cap_ms)
    between adjacent segments at extraction time regardless of the original
    gap length.

    Returns [[(start_ms, end_ms), ...], ...] — each inner list is a group
    of VAD segments to concatenate into one output chunk.
    """
    if not vad_segments:
        return []

    MAX_MS = int(max_s * 1000)
    PAUSE_CAP_MS = pause_cap_ms

    # Accumulate segments, tracking estimated total duration (speech + pauses)
    groups = []
    cur_chunk = []
    cur_est_total = 0     # speech + estimated pauses so far
    cur_last_end = None   # end of last segment in current chunk

    for s, e in vad_segments:
        seg_dur = e - s

        # Estimate how much silence would be inserted before this segment
        if cur_last_end is not None:
            est_pause = min(s - cur_last_end, PAUSE_CAP_MS)
        else:
            est_pause = 0

        new_total = cur_est_total + est_pause + seg_dur

        if new_total > MAX_MS and cur_chunk:
            groups.append(cur_chunk)
            cur_chunk = [(s, e)]
            cur_est_total = seg_dur
        else:
            cur_chunk.append((s, e))
            cur_est_total = new_total

        cur_last_end = e

    if cur_chunk:
        groups.append(cur_chunk)

    # Split single segments that still exceed MAX_MS
    final = []
    for group in groups:
        if len(group) == 1:
            s, e = group[0]
            dur_ms = e - s
            if dur_ms > MAX_MS:
                n = max(2, round(dur_ms / MAX_MS))
                piece = dur_ms / n
                for j in range(n):
                    p_s = int(s + j * piece)
                    p_e = int(s + (j + 1) * piece) if j < n - 1 else e
                    final.append([(p_s, p_e)])
                continue
        final.append(group)

    return final


# ---------------------------------------------------------------------------
# SRT output
# ---------------------------------------------------------------------------
def _ms_to_srt_timestamp(ms: int) -> str:
    """Convert milliseconds to SRT timestamp HH:MM:SS,mmm."""
    h = ms // 3600000
    ms %= 3600000
    m = ms // 60000
    ms %= 60000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def segments_to_srt(segments: list, output_srt: str) -> str:
    """Write segments to an SRT subtitle file. Returns the file path."""
    os.makedirs(os.path.dirname(output_srt) if os.path.dirname(output_srt) else ".", exist_ok=True)

    with open(output_srt, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments):
            idx = i + 1
            text = seg.get("text", "").strip()
            if not text:
                continue

            start_ms = seg.get("start_ms", 0)
            end_ms = seg.get("end_ms", 0)
            start_str = _ms_to_srt_timestamp(start_ms)
            end_str = _ms_to_srt_timestamp(end_ms)

            f.write(f"{idx}\n{start_str} --> {end_str}\n{text}\n\n")

    return output_srt
