import os
import soundfile as sf
import numpy as np
from kokoro import KPipeline
from pydub import AudioSegment

def text_file_to_mp3(input_txt_path, output_mp3_path, voice='af_sarah', lang_code='a', speed=1.0):
    """
    Reads a local text file, synthesizes speech via Kokoro-82M, 
    and exports it cleanly as an MP3 file.
    """
    if not os.path.exists(input_txt_path):
        raise FileNotFoundError(f"The input text file '{input_txt_path}' was not found.")

    print(f" Reading text from: {input_txt_path}")
    with open(input_txt_path, 'r', encoding='utf-8') as f:
        text_content = f.read().strip()

    if not text_content:
        print("Warning: The text file is empty. Nothing to generate.")
        return

    print(" Initializing Kokoro-82M Pipeline...")
    # 'a' = American English, 'b' = British English
    pipeline = KPipeline(lang_code=lang_code, device='cuda')

    print(f" Synthesizing speech using voice: '{voice}'...")
    all_chunks = []
    
    # Generate speech; Kokoro automatically splits long text into digestible segments
    generator = pipeline(text_content, voice=voice, speed=speed)
    
    for graphemes, phonemes, audio in generator:
        if audio is not None and len(audio) > 0:
            all_chunks.append(audio)

    if not all_chunks:
        print("Error: No audio data was generated.")
        return

    # Seamlessly concatenate the generated raw audio arrays
    combined_audio_raw = np.concatenate(all_chunks)
    
    # Kokoro natively synthesizes audio output at a strict 24kHz sample rate
    sample_rate = 24000
    temp_wav_path = "temp_output.wav"

    print(" Writing raw audio buffer to temporary WAV file...")
    sf.write(temp_wav_path, combined_audio_raw, sample_rate)

    print(f" Encoding and converting to high-quality MP3: {output_mp3_path}")
    # Convert the WAV file to MP3 using pydub
    audio_segment = AudioSegment.from_wav(temp_wav_path)
    audio_segment.export(output_mp3_path, format="mp3", bitrate="192k")

    # Clean up the intermediate file
    if os.path.exists(temp_wav_path):
        os.remove(temp_wav_path)

    print(" Done! Audio generation completed successfully.")

if __name__ == "__main__":
    # Define your local system paths
    INPUT_FILE = "test.txt"
    OUTPUT_FILE = "output_narration.mp3"

    # Create a quick mock text file if you don't have one ready
    if not os.path.exists(INPUT_FILE):
        with open(INPUT_FILE, "w", encoding="utf-8") as mock_f:
            mock_f.write("Welcome back. Kokoro is an open-weight text to speech model with eighty-two million parameters. It runs instantly on your local computer.")

    # Run the pipeline
    # Available voices include: af_sarah, af_bella, af_nicole, am_adam, am_michael, bf_emma, bm_george
    text_file_to_mp3(
        input_txt_path=INPUT_FILE, 
        output_mp3_path=OUTPUT_FILE, 
        voice='af_heart', 
        speed=1.0
    )