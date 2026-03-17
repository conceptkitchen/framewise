#!/usr/bin/env python3
"""
Framewise — AI video comprehension through sequential frame analysis.

Takes any video, extracts dense frames + transcription (via Groq Whisper),
groups them into action sequences (scenes), and outputs a synced storyboard
that any multimodal AI can read to understand what happened.

The unit of comprehension is the SCENE, not the frame.
Sequential frames = motion understanding. The delta between frames IS video.

Usage:
    python3 framewise.py <video>                    # Process a video
    python3 framewise.py <video> --fast             # Half the frames
    python3 framewise.py <video> --fps 2            # Custom FPS
    python3 framewise.py <video> --scene-len 10     # Shorter scenes
    python3 framewise.py <video> -o output.md       # Custom output path

Requires: ffmpeg, GROQ_API_KEY env var (or falls back to local Whisper)
"""

import sys
import os
import json
import subprocess
import tempfile
import time
import glob
import re
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

# Groq API config
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_WHISPER_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
WHISPER_MODEL = "whisper-large-v3"

# Supported video extensions
VIDEO_EXTS = {".mov", ".mp4", ".avi", ".mkv", ".webm", ".m4v"}


def get_video_duration(video_path):
    """Get video duration in seconds using ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
        capture_output=True, text=True
    )
    return float(result.stdout.strip())


def extract_frames(video_path, fps, frame_dir):
    """Extract frames at specified FPS using ffmpeg."""
    print(f"  Extracting frames at {fps} fps...")
    start = time.time()

    frame_pattern = str(frame_dir / "frame_%04d.jpg")
    subprocess.run(
        ["ffmpeg", "-i", str(video_path), "-vf", f"fps={fps}",
         "-q:v", "3", "-loglevel", "error", frame_pattern],
        check=True
    )

    frames = sorted(glob.glob(str(frame_dir / "frame_*.jpg")))
    elapsed = time.time() - start
    print(f"  Extracted {len(frames)} frames in {elapsed:.1f}s")
    return frames


def extract_audio(video_path, frame_dir):
    """Extract audio as WAV for transcription."""
    audio_path = frame_dir / "audio.wav"
    subprocess.run(
        ["ffmpeg", "-i", str(video_path), "-vn", "-acodec", "pcm_s16le",
         "-ar", "16000", "-ac", "1", "-loglevel", "error", str(audio_path)],
        check=True
    )
    return audio_path


def chunk_audio(audio_path, frame_dir, chunk_seconds=300):
    """Split audio into chunks if file exceeds Groq's 25MB limit."""
    file_size = os.path.getsize(audio_path)
    max_size = 24 * 1024 * 1024

    if file_size <= max_size:
        return [audio_path]

    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
        capture_output=True, text=True
    )
    duration = float(result.stdout.strip())

    chunks = []
    offset = 0
    chunk_idx = 0
    while offset < duration:
        chunk_path = frame_dir / f"audio_chunk_{chunk_idx:03d}.wav"
        subprocess.run(
            ["ffmpeg", "-i", str(audio_path), "-ss", str(offset),
             "-t", str(chunk_seconds), "-acodec", "pcm_s16le",
             "-ar", "16000", "-ac", "1", "-loglevel", "error", str(chunk_path)],
            check=True
        )
        chunks.append((chunk_path, offset))
        offset += chunk_seconds
        chunk_idx += 1

    return chunks


def transcribe_groq(audio_path, time_offset=0):
    """Transcribe audio using Groq Whisper API via curl."""
    print(f"  Transcribing via Groq API (whisper-large-v3)...")
    start = time.time()

    result = subprocess.run(
        ["curl", "-s", "-X", "POST", GROQ_WHISPER_URL,
         "-H", f"Authorization: Bearer {GROQ_API_KEY}",
         "-F", f"file=@{audio_path}",
         "-F", f"model={WHISPER_MODEL}",
         "-F", "response_format=verbose_json",
         "-F", "timestamp_granularities[]=segment",
         "-F", "language=en"],
        capture_output=True, text=True, timeout=120
    )

    if result.returncode != 0:
        print(f"  Groq API error. Falling back to local Whisper...")
        return transcribe_local(audio_path, time_offset)

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        print(f"  Invalid response. Falling back to local Whisper...")
        return transcribe_local(audio_path, time_offset)

    if "error" in data:
        print(f"  Groq API error: {data['error']}. Falling back...")
        return transcribe_local(audio_path, time_offset)

    elapsed = time.time() - start
    print(f"  Transcribed in {elapsed:.1f}s via Groq")

    segments = []
    if "segments" in data:
        for seg in data["segments"]:
            segments.append({
                "start": seg["start"] + time_offset,
                "end": seg["end"] + time_offset,
                "text": seg["text"].strip()
            })
    else:
        segments.append({
            "start": time_offset,
            "end": time_offset + 999,
            "text": data.get("text", "")
        })

    return segments


def transcribe_local(audio_path, time_offset=0):
    """Fallback: local Whisper transcription."""
    print("  Transcribing locally with Whisper...")
    frame_dir = Path(audio_path).parent

    result = subprocess.run(
        ["whisper", str(audio_path), "--model", "base", "--language", "en",
         "--output_format", "json", "--output_dir", str(frame_dir)],
        capture_output=True, text=True
    )

    json_path = frame_dir / (Path(audio_path).stem + ".json")
    if json_path.exists():
        with open(json_path) as f:
            data = json.load(f)
        segments = []
        for seg in data.get("segments", []):
            segments.append({
                "start": seg["start"] + time_offset,
                "end": seg["end"] + time_offset,
                "text": seg["text"].strip()
            })
        return segments

    return [{"start": time_offset, "end": time_offset + 999, "text": result.stdout}]


def format_timestamp(seconds):
    """Format seconds as M:SS."""
    m = int(seconds) // 60
    s = int(seconds) % 60
    return f"{m}:{s:02d}"


def detect_visual_scenes(video_path):
    """Use ffmpeg scene detection to find visual change timestamps."""
    print("  Detecting visual scene changes...")
    start = time.time()

    result = subprocess.run(
        ["ffmpeg", "-i", str(video_path), "-vf",
         "select='gt(scene,0.01)',showinfo",
         "-vsync", "vfr", "-f", "null", "/dev/null"],
        capture_output=True, text=True, timeout=120
    )

    timestamps = []
    for line in result.stderr.split('\n'):
        match = re.search(r'pts_time:\s*(\d+\.?\d*)', line)
        if match:
            timestamps.append(float(match.group(1)))

    elapsed = time.time() - start
    print(f"  Found {len(timestamps)} visual changes in {elapsed:.1f}s")
    return timestamps


def detect_transcript_scenes(segments, min_gap=2.0):
    """Find scene boundaries from natural speech pauses."""
    boundaries = []
    for i in range(1, len(segments)):
        gap = segments[i]["start"] - segments[i-1]["end"]
        if gap >= min_gap:
            boundaries.append(segments[i]["start"])

    print(f"  Found {len(boundaries)} transcript boundaries (gaps > {min_gap}s)")
    return boundaries


def build_scene_boundaries(visual_times, transcript_times, duration, target_scene_len=15):
    """Merge visual + transcript signals into final scene boundaries."""
    all_boundaries = sorted(set([0.0] + visual_times + transcript_times))

    merged = [0.0]
    for t in all_boundaries[1:]:
        if t - merged[-1] >= target_scene_len:
            merged.append(t)

    min_scenes = max(5, int(duration / 60))
    if len(merged) < min_scenes and len(all_boundaries) > min_scenes:
        merged = [0.0]
        half_target = target_scene_len / 2
        for t in all_boundaries[1:]:
            if t - merged[-1] >= half_target:
                merged.append(t)

    if len(merged) < min_scenes and len(transcript_times) > 0:
        merged = [0.0] + sorted(transcript_times)
        final = [0.0]
        for t in merged[1:]:
            if t - final[-1] >= 5.0:
                final.append(t)
        merged = final

    print(f"  Final: {len(merged)} scenes (target ~{target_scene_len}s each)")
    return merged


def group_frames_into_scenes(frames, scene_boundaries, fps, segments, duration):
    """Group frames into action sequences with key frames (start/mid/end)."""
    scenes = []

    for i in range(len(scene_boundaries)):
        start_time = scene_boundaries[i]
        end_time = scene_boundaries[i + 1] if i + 1 < len(scene_boundaries) else duration

        scene_frames = []
        for j, frame_path in enumerate(frames):
            frame_time = j / fps
            if start_time <= frame_time < end_time:
                scene_frames.append({
                    'path': frame_path,
                    'time': frame_time,
                    'time_str': format_timestamp(frame_time)
                })

        if not scene_frames:
            continue

        scene_transcript_parts = []
        for seg in segments:
            if seg['start'] < end_time and seg['end'] > start_time:
                scene_transcript_parts.append(seg['text'])

        key_frames = [scene_frames[0]]
        if len(scene_frames) > 2:
            key_frames.append(scene_frames[len(scene_frames) // 2])
        if len(scene_frames) > 1:
            key_frames.append(scene_frames[-1])

        scenes.append({
            'index': i + 1,
            'start': start_time,
            'end': end_time,
            'start_str': format_timestamp(start_time),
            'end_str': format_timestamp(end_time),
            'duration': end_time - start_time,
            'frame_count': len(scene_frames),
            'key_frames': key_frames,
            'all_frames': scene_frames,
            'transcript': ' '.join(scene_transcript_parts).strip(),
        })

    return scenes


def generate_storyboard(video_path, scenes, segments, duration, fps, total_frames, output_path, frame_dir):
    """Generate markdown storyboard organized by action sequences."""
    lines = []
    lines.append(f"# Video: {Path(video_path).name}")
    lines.append(f"**Duration:** {format_timestamp(duration)} | **Frames:** {total_frames} "
                 f"| **Scenes:** {len(scenes)} | **FPS:** {fps}")
    lines.append(f"**Source:** `{video_path}`")
    lines.append(f"**Processed:** {datetime.now().strftime('%Y-%m-%d %I:%M %p')}")
    lines.append(f"**Frame dir:** `{frame_dir}`")
    lines.append("")

    avg_scene_dur = duration / len(scenes) if scenes else 0
    lines.append(f"*{len(scenes)} action sequences. Avg: {avg_scene_dur:.1f}s. "
                 f"Key frames (start -> mid -> end) show the action delta.*")
    lines.append("")

    lines.append("## Full Transcript")
    lines.append("")
    for seg in segments:
        lines.append(f"**[{format_timestamp(seg['start'])}]** {seg['text']}")
    lines.append("")
    lines.append("---")
    lines.append("")

    lines.append("## Action Sequences")
    lines.append("")

    for scene in scenes:
        lines.append(f"### Scene {scene['index']} "
                     f"[{scene['start_str']} \u2192 {scene['end_str']}] "
                     f"({scene['frame_count']} frames, {scene['duration']:.0f}s)")
        lines.append("")

        if scene['transcript']:
            lines.append(f"> {scene['transcript']}")
            lines.append("")

        labels = {1: ["frame"], 2: ["start", "end"], 3: ["start", "mid", "end"]}
        frame_labels = labels.get(len(scene['key_frames']), ["start", "mid", "end"])
        for kf, label in zip(scene['key_frames'], frame_labels):
            lines.append(f"**[{kf['time_str']}]** *{label}*")
            lines.append(f"![{label}]({kf['path']})")
            lines.append("")

        if scene['frame_count'] > 3:
            first_name = Path(scene['all_frames'][0]['path']).name
            last_name = Path(scene['all_frames'][-1]['path']).name
            lines.append(f"*All {scene['frame_count']} frames: "
                         f"`{first_name}` through `{last_name}`*")
            lines.append("")

        lines.append("---")
        lines.append("")

    with open(output_path, "w") as f:
        f.write("\n".join(lines))

    return output_path


def main():
    if not GROQ_API_KEY:
        print("WARNING: GROQ_API_KEY not set. Will use local Whisper as fallback.")

    args = sys.argv[1:]
    fast_mode = "--fast" in args
    if "--fast" in args:
        args.remove("--fast")

    custom_fps = None
    if "--fps" in args:
        fps_idx = args.index("--fps")
        custom_fps = float(args[fps_idx + 1])
        args.pop(fps_idx + 1)
        args.pop(fps_idx)

    target_scene_len = 15
    if "--scene-len" in args:
        sl_idx = args.index("--scene-len")
        target_scene_len = float(args[sl_idx + 1])
        args.pop(sl_idx + 1)
        args.pop(sl_idx)

    output_file = None
    if "-o" in args:
        o_idx = args.index("-o")
        output_file = args[o_idx + 1]
        args.pop(o_idx + 1)
        args.pop(o_idx)

    if not args:
        print("Usage: python3 framewise.py <video> [--fast] [--fps N] [--scene-len N] [-o output.md]")
        sys.exit(1)

    video_path = Path(args[0]).expanduser().resolve()
    if not video_path.exists():
        print(f"File not found: {video_path}")
        sys.exit(1)

    fps = custom_fps or (0.5 if fast_mode else 1.0)
    frame_dir = Path(tempfile.mkdtemp(prefix="framewise-"))

    if not output_file:
        output_file = f"{datetime.now().strftime('%Y-%m-%d')}-{video_path.stem}.md"

    duration = get_video_duration(video_path)
    print(f"\n{'='*60}")
    print(f"Framewise")
    print(f"{'='*60}")
    print(f"Video: {video_path.name}")
    print(f"Duration: {format_timestamp(duration)} | FPS: {fps}")
    print(f"Est. frames: {int(duration * fps)} | Target scene: ~{target_scene_len}s")
    print(f"{'='*60}")

    total_start = time.time()

    print("\n[1/4] Extracting frames + audio + scene data...")
    with ThreadPoolExecutor(max_workers=3) as executor:
        frame_future = executor.submit(extract_frames, video_path, fps, frame_dir)
        audio_future = executor.submit(extract_audio, video_path, frame_dir)
        scene_future = executor.submit(detect_visual_scenes, video_path)

        frames = frame_future.result()
        audio_path = audio_future.result()
        visual_times = scene_future.result()

    print("\n[2/4] Transcribing...")
    chunks = chunk_audio(audio_path, frame_dir)
    if isinstance(chunks[0], tuple):
        all_segments = []
        for chunk_path, offset in chunks:
            segs = transcribe_groq(chunk_path, time_offset=offset) if GROQ_API_KEY else transcribe_local(chunk_path, time_offset=offset)
            all_segments.extend(segs)
        segments = all_segments
    else:
        segments = transcribe_groq(chunks[0]) if GROQ_API_KEY else transcribe_local(chunks[0])

    print("\n[3/4] Building action sequences...")
    transcript_times = detect_transcript_scenes(segments)
    scene_boundaries = build_scene_boundaries(
        visual_times, transcript_times, duration, target_scene_len
    )
    scenes = group_frames_into_scenes(frames, scene_boundaries, fps, segments, duration)
    print(f"  {len(scenes)} action sequences created")

    print("\n[4/4] Writing storyboard...")
    out = generate_storyboard(video_path, scenes, segments, duration, fps, len(frames), output_file, frame_dir)

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"Done in {total_elapsed:.1f}s")
    print(f"Storyboard: {out}")
    print(f"Frames: {len(frames)} | Scenes: {len(scenes)} | Segments: {len(segments)}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
