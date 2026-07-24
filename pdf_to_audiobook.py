import os
import re
import math
import shutil
import subprocess
import numpy as np
import torch
from scipy.io import wavfile
from pypdf import PdfReader
from kokoro import KPipeline


def clean_technical_pdf_text(text: str) -> str:
    """
    Cleans raw PDF text and strips unpronounceable LaTeX/math symbols
    to keep TTS narration fluid for technical textbooks like PRML.
    """
    text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    text = re.sub(r'\\[a-zA-Z]+', ' ', text)
    text = re.sub(r'[\{\}\_\^\\\$]', ' ', text)
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


def extract_text_range(reader: PdfReader, start_page: int, end_page: int) -> str:
    extracted_pages = []
    for i in range(start_page - 1, end_page):
        raw_text = reader.pages[i].extract_text()
        if raw_text:
            cleaned = clean_technical_pdf_text(raw_text)
            if cleaned:
                extracted_pages.append(cleaned)

    return "\n\n".join(extracted_pages)


def concat_wav_chunks_to_mp3(temp_dir: str, output_mp3_path: str):
    """
    Concatenates all batch WAV chunks in temp_dir using ffmpeg directly into an MP3.
    """
    print(f"⚙️ Stitching chunks and encoding MP3: {output_mp3_path}...")
    
    list_file_path = os.path.join(temp_dir, "file_list.txt")
    
    # Gather all WAV chunks in numerical order
    wav_files = sorted(
        [f for f in os.listdir(temp_dir) if f.endswith(".wav")],
        key=lambda x: int(re.search(r'\d+', x).group())
    )

    if not wav_files:
        print("⚠️ Error: No audio chunks found to concatenate.")
        return

    # Write file list for ffmpeg concat demuxer
    with open(list_file_path, "w", encoding="utf-8") as f:
        for wav_file in wav_files:
            abs_path = os.path.abspath(os.path.join(temp_dir, wav_file))
            # Escape backslashes and single quotes for ffmpeg list file on Windows
            safe_path = abs_path.replace("\\", "/").replace("'", "'\\''")
            f.write(f"file '{safe_path}'\n")

    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "concat", "-safe", "0", 
                "-i", list_file_path, 
                "-codec:a", "libmp3lame", "-b:a", "192k", 
                output_mp3_path
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        print(f" Success! Saved: {output_mp3_path}")
    except FileNotFoundError:
        print("⚠️ 'ffmpeg' not found on system PATH. Install ffmpeg to enable MP3 encoding.")


def synthesize_chunk_to_mp3(
    text: str, 
    pipeline: KPipeline, 
    output_mp3_path: str, 
    voice: str = 'af_heart', 
    speed: float = 1.0,
    part_title: str = ""
):
    """
    Synthesizes audio using scipy.io.wavfile (bypassing libsndfile entirely).
    Converts float32 audio -> 16-bit PCM numpy arrays directly.
    """
    print(f"🎙️ Synthesizing {part_title} ({len(text.split())} words)...")
    
    # Simple clean folder name without special characters
    safe_name = re.sub(r'[^\w\-]', '_', os.path.basename(output_mp3_path).replace('.mp3', ''))
    temp_dir = os.path.abspath(f"temp_chunks_{safe_name}")
    os.makedirs(temp_dir, exist_ok=True)

    generator = pipeline(text, voice=voice, speed=speed)
    sample_rate = 24000
    segment_counter = 0

    for _, _, audio in generator:
        if audio is not None:
            # 1. Convert CUDA/CPU PyTorch Tensor -> CPU NumPy array
            if isinstance(audio, torch.Tensor):
                audio = audio.detach().cpu().numpy()
            
            # 2. Ensure 1D numpy array
            audio = np.asarray(audio, dtype=np.float32).squeeze()

            if audio.size == 0:
                continue

            # 3. Sanitize NaNs and clip audio to range [-1.0, 1.0]
            audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
            audio = np.clip(audio, -1.0, 1.0)

            # 4. Convert float32 [-1.0, 1.0] to int16 PCM for standard WAV write
            audio_int16 = (audio * 32767).astype(np.int16)

            segment_counter += 1
            chunk_file = os.path.join(temp_dir, f"chunk_{segment_counter:06d}.wav")
            
            # 5. Write WAV using SciPy (No libsndfile dependency!)
            wavfile.write(chunk_file, sample_rate, audio_int16)

            if segment_counter % 100 == 0:
                print(f"   Processed {segment_counter} audio segments...")

    print(f" Finished synthesis pass ({segment_counter} total segments).")
    
    # Merge WAV chunks into final MP3
    concat_wav_chunks_to_mp3(temp_dir, output_mp3_path)

    # Clean up temporary WAV directory
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)


def generate_audiobook_in_chunks(
    pdf_path: str,
    output_prefix: str = "Audiobook",
    chunk_page_size: int = 300,
    voice: str = 'af_heart',
    lang_code: str = 'a',
    speed: float = 1.0
):
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

    print(f"📖 Inspecting PDF file: {pdf_path}")
    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)
    print(f" Total PDF pages detected: {total_pages}")

    if total_pages == 0:
        print("Error: PDF contains 0 pages.")
        return

    total_volumes = math.ceil(total_pages / chunk_page_size)
    print(f" Output planned: {total_volumes} volume(s) ({chunk_page_size} pages per volume).")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"⚙️ Initializing Kokoro Pipeline on [{device.upper()}]...")
    pipeline = KPipeline(lang_code=lang_code, repo_id='hexgrad/Kokoro-82M', device=device)

    for vol in range(total_volumes):
        start_page = (vol * chunk_page_size) + 1
        end_page = min((vol + 1) * chunk_page_size, total_pages)
        
        output_filename = f"{output_prefix}_Part_{vol + 1}_pages_{start_page}_{end_page}.mp3"
        part_title = f"{os.path.basename(pdf_path)} - Part {vol + 1} (Pages {start_page}-{end_page})"

        print(f"\n==================================================")
        print(f"▶️ Processing Volume {vol + 1}/{total_volumes}: Pages {start_page} to {end_page}")
        print(f"==================================================")

        chunk_text = extract_text_range(reader, start_page, end_page)

        if not chunk_text:
            print(f"⚠️ No readable text found in pages {start_page}-{end_page}. Skipping volume...")
            continue

        synthesize_chunk_to_mp3(
            text=chunk_text,
            pipeline=pipeline,
            output_mp3_path=output_filename,
            voice=voice,
            speed=speed,
            part_title=part_title
        )

    print("\n All volumes generated successfully!")


if __name__ == "__main__":
    PDF_FILE = "test.pdf"
    
    generate_audiobook_in_chunks(
        pdf_path=PDF_FILE,
        output_prefix="output_audiobook",
        chunk_page_size=300,
        voice='af_heart',
        speed=1.0
    )