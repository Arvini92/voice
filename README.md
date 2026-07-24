# Kokoro TTS Audiobook & Text Synthesizer

Local, high-quality text-to-speech generation powered by the **Kokoro-82M** open-weight model. This repository contains two lightweight Python workflows: single text-file narration and large-scale technical PDF audiobook conversion with automated text sanitization and multi-volume chunking.

---

## Features

- **Local Inference:** Powered by Kokoro-82M with CUDA support for rapid synthesis.
- **LaTeX & Technical Cleaning:** Automatically strips unpronounceable math formatting (LaTeX symbols, standalone numbers, inline linebreaks) to ensure smooth technical textbook narration.
- **Crash-Resistant Pipeline:** Bypasses native `libsndfile` limitations on Windows by leveraging `scipy.io.wavfile` and direct `ffmpeg` encoding.
- **Large PDF Handling:** Splits massive books into configurable volume chunks (e.g., 300 pages/part) to prevent memory pressure and massive file write failures.

---

## Prerequisites & Installation

### 1. System Dependencies
Ensure **`ffmpeg`** is installed on your machine and available in your system's PATH.

- **Windows:** Download via `winget install ffmpeg` or from [Gyan.dev](https://www.gyan.dev/ffmpeg/builds/).
- **Linux:** `sudo apt install ffmpeg`
- **macOS:** `brew install ffmpeg`

### 2. Python Environment & Libraries

```bash
# Install PyTorch with CUDA support (adjust for your CUDA version if needed)
pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)

# Install repository dependencies
pip install kokoro pypdf scipy pydub numpy
```
Note: On Windows, if using pydub or espeak, ensure your environment path variables are configured.

Usage
1. Simple Text to MP3 (text_to_speech.py)
Generates an MP3 directly from a .txt file. Ideal for short documents, articles, or scripts.

```bash
python text_to_speech.py
```

Script breakdown:
Reads target .txt file.
Runs inference via KPipeline.
Concatenates audio segments in memory and exports a 192kbps MP3 via pydub.

2. Technical PDF Audiobook Generator (pdf_to_audiobook.py)
Designed for large documents and heavy technical textbooks

```bash
python pdf_to_audiobook.py
```
Key Configuration Options:
generate_audiobook_in_chunks(
    pdf_path="your_book.pdf",
    output_prefix="Book_Title",
    chunk_page_size=300,  # Pages per volume
    voice='af_heart',     # Selected voice
    speed=1.0             # Playback speed multiplier
)

How it handles heavy processing:

Extracts and cleans text page-by-page.
Strips raw math/LaTeX operators to prevent robotic artifacts.
Generates short WAV chunks per segment using scipy float32 to int16 PCM conversion.
Uses ffmpeg demuxing to seamlessly stitch intermediate audio chunks into cohesive MP3 volumes without hitting memory limits.

Supported Voices
Kokoro supports several high-quality voices out of the box:

| Voice Code | Gender / Style | Accent |
| :--- | :--- | :--- |
| af_heart | Female (Heart) | American |
| af_sarah | Female (Sarah) | American |
| af_bella | Female (Bella) | American |
| af_nicole | Female (Nicole) | American |
| am_adam | Male (Adam) | American |
| am_michael | Male (Michael) | American |
| bf_emma | Female (Emma) | British |
| bm_george | Male (George) | British |

Project Structure

```text
├── text_to_speech.py        # Single file script for .txt -> .mp3
├── pdf_to_audiobook.py      # Multi-volume chunking script for .pdf -> .mp3
├── README.md                # Project documentation
└── requirements.txt         # Dependency list
```