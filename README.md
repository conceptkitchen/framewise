# Framewise

Video comprehension through frame extraction and scene-level analysis. Reconstructs video understanding from two signals AI models CAN process: images (multimodal) and text (transcript).

The unit of comprehension is the **scene**, not the frame. A scene is a group of frames where the same action is happening. Like a baseball swing: frames 1-10 are the wind-up, frames 11-20 are ball flight, frames 21-40 are the announcer calling home run. Each is ONE action, not 40 individual images.

## How It Works

1. **Parallel extraction** - Frames at 1fps via ffmpeg, audio via ffmpeg, visual scene detection via ffmpeg scene filter. All three run simultaneously.
2. **Transcription** - Groq whisper-large-v3 API with chunking for large files. Local Whisper fallback if Groq is unavailable.
3. **Dual-signal scene detection** - Visual (pixel-level frame comparison for slide transitions and camera cuts) + transcript (speech pauses > 2 seconds for topic changes). Both signals merged with minimum scene duration.
4. **Storyboard generation** - Markdown output organized by scenes. Each scene includes time range, frame count, key frames (start/mid/end), and synced transcript.

## Usage

```bash
# Basic
python3 framewise.py video.mov

# Custom output path
python3 framewise.py video.mov -o analysis.md

# Fast mode (half the frames)
python3 framewise.py video.mov --fast

# Custom FPS
python3 framewise.py video.mov --fps 2

# Shorter/longer scenes
python3 framewise.py video.mov --scene-len 10
```

## Output

A markdown storyboard organized by scenes:

```
### Scene 5 [1:42 -> 2:15] (17 frames, 15s)
> "And what we found is that 94% of the prompts..."
[start frame] [mid frame] [end frame]
```

Key frames show the arc of each action. The delta between start and end IS the understanding.

## Requirements

- Python 3.8+
- ffmpeg (installed and on PATH)
- `GROQ_API_KEY` environment variable (for Groq Whisper transcription)
- Optional: local Whisper (`pip install openai-whisper`) as fallback

## Performance

- **8-minute video:** ~30 seconds total
  - Groq transcription: ~20s
  - Frame extraction: ~7s
  - Scene detection: ~7s (parallel with frames)
  - Grouping + storyboard: <1s

## Limitations

- Not native video processing. This is reconstruction from frames + transcript.
- 1fps misses sub-second motion. Use `--fps 2` or higher for fast action.
- Scene detection is imperfect for gradual-change videos (handheld camera). Transcript-based detection compensates.
- Temp frames are in `/tmp/` and get cleaned by the OS. The storyboard text persists.
- Audio is sent to Groq API by default. Set `GROQ_API_KEY=""` to force local Whisper.

## License

MIT
