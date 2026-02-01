#!/usr/bin/env python3
"""
Example usage of the video dubbing pipeline.

This script demonstrates how to use the dubbing pipeline programmatically.

Usage:
    python examples/basic_usage.py video.mp4 --target-lang es

Requirements:
    - Set HF_TOKEN environment variable
    - Install dependencies: pip install -e ".[all]"
"""

import os
import sys
import argparse
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def example_full_pipeline(video_path: str, target_lang: str, output_path: str = None):
    """
    Example: Run the complete dubbing pipeline.
    
    Args:
        video_path: Path to input video
        target_lang: Target language code
        output_path: Optional output path
    """
    from dubbing import DubbingPipeline
    
    print("=" * 60)
    print("Full Pipeline Example")
    print("=" * 60)
    
    # Initialize pipeline with HuggingFace token
    pipeline = DubbingPipeline(
        hf_token=os.environ.get("HF_TOKEN"),
        device="auto"  # Uses MPS on Apple Silicon
    )
    
    # Process video
    result = pipeline.process(
        video_path=video_path,
        target_language=target_lang,
        output_path=output_path
    )
    
    if result.success:
        print(f"\n✅ Success!")
        print(f"Output: {result.output_path}")
        print(f"Duration: {result.video_duration:.1f}s")
        print(f"Speakers: {result.num_speakers}")
        print(f"Processing time: {result.total_time:.1f}s")
        
        # Save detailed report
        result.save_report("dubbing_report.json")
    else:
        print(f"\n❌ Failed: {result.error}")
    
    return result


def example_step_by_step(video_path: str, target_lang: str):
    """
    Example: Process video step by step.
    
    This gives you more control over each stage.
    """
    from dubbing import (
        AudioExtractor,
        Diarizer,
        Transcriber,
        Translator,
        VoiceCloner,
        AudioMerger
    )
    
    print("=" * 60)
    print("Step-by-Step Example")
    print("=" * 60)
    
    hf_token = os.environ.get("HF_TOKEN")
    
    # Step 1: Extract audio
    print("\n1. Extracting audio...")
    extractor = AudioExtractor()
    audio_path = extractor.extract(video_path)
    duration = extractor.get_duration(video_path)
    print(f"   Audio extracted: {audio_path}")
    
    # Step 2: Diarize speakers
    print("\n2. Diarizing speakers...")
    diarizer = Diarizer(hf_token=hf_token)
    diarization = diarizer.process(audio_path)
    print(f"   Found {diarization.num_speakers} speakers")
    
    # Step 3: Extract speaker samples
    print("\n3. Extracting voice samples...")
    speaker_samples = diarizer.extract_speaker_samples(audio_path, diarization)
    for speaker, sample_path in speaker_samples.items():
        print(f"   {speaker}: {sample_path}")
    
    # Step 4: Transcribe
    print("\n4. Transcribing...")
    transcriber = Transcriber(model_name="large-v3-turbo")
    transcription = transcriber.process(audio_path)
    transcription = transcriber.align_with_speakers(transcription, diarization)
    print(f"   Language: {transcription.language}")
    print(f"   Segments: {len(transcription.segments)}")
    
    # Step 5: Translate
    print("\n5. Translating...")
    translator = Translator(provider="nllb")
    translation = translator.translate(transcription, target_lang=target_lang)
    print(f"   Translated to: {target_lang}")
    
    # Step 6: Synthesize with cloned voices
    print("\n6. Synthesizing voices...")
    cloner = VoiceCloner()
    synthesis = cloner.synthesize(translation, speaker_samples, language=target_lang)
    print(f"   Synthesized {len(synthesis.segments)} segments")
    
    # Step 7: Merge audio
    print("\n7. Merging audio...")
    merger = AudioMerger()
    segments_data = [s.to_dict() for s in synthesis.segments]
    merged_audio = merger.merge_segments(segments_data, total_duration=duration)
    print(f"   Merged audio: {merged_audio}")
    
    # Step 8: Replace audio in video (without lip sync for this example)
    print("\n8. Creating final video...")
    output_video = merger.replace_audio_in_video(
        video_path,
        merged_audio,
        f"output_{target_lang}.mp4"
    )
    print(f"   Output: {output_video}")
    
    print("\n✅ Step-by-step processing complete!")
    return output_video


def example_transcription_only(video_path: str):
    """
    Example: Only transcribe a video.
    """
    from dubbing import AudioExtractor, Transcriber
    import json
    
    print("=" * 60)
    print("Transcription Only Example")
    print("=" * 60)
    
    # Extract audio
    extractor = AudioExtractor()
    audio_path = extractor.extract(video_path)
    
    # Transcribe
    transcriber = Transcriber()
    result = transcriber.process(audio_path)
    
    print(f"\nLanguage detected: {result.language}")
    print(f"Segments: {len(result.segments)}")
    print(f"\nFull transcription:")
    print("-" * 40)
    print(result.text[:1000] + "..." if len(result.text) > 1000 else result.text)
    
    # Save to JSON
    with open("transcription.json", "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
    print(f"\nSaved to: transcription.json")
    
    return result


def example_translation_providers(text: str, target_lang: str = "es"):
    """
    Example: Compare different translation providers.
    """
    from dubbing.translation.base import Translator
    
    print("=" * 60)
    print("Translation Providers Example")
    print("=" * 60)
    
    print(f"\nOriginal: {text}")
    print(f"Target: {target_lang}")
    print("-" * 40)
    
    providers = ["nllb", "google"]
    
    for provider in providers:
        try:
            translator = Translator(provider=provider)
            translated = translator.translate_text(text, target_lang, source_lang="en")
            print(f"\n{provider.upper()}: {translated}")
        except Exception as e:
            print(f"\n{provider.upper()}: Error - {e}")


def main():
    parser = argparse.ArgumentParser(description="Video dubbing examples")
    parser.add_argument("video", nargs="?", help="Path to video file")
    parser.add_argument("--target-lang", "-t", default="es", help="Target language")
    parser.add_argument("--example", "-e", 
                       choices=["full", "step", "transcribe", "translate"],
                       default="full",
                       help="Example to run")
    
    args = parser.parse_args()
    
    if args.example == "translate":
        example_translation_providers(
            "Hello, this is a test of the translation system.",
            args.target_lang
        )
        return
    
    if not args.video:
        print("Error: Video path required")
        print("Usage: python basic_usage.py video.mp4 --target-lang es")
        sys.exit(1)
    
    if not Path(args.video).exists():
        print(f"Error: Video not found: {args.video}")
        sys.exit(1)
    
    if args.example == "full":
        example_full_pipeline(args.video, args.target_lang)
    elif args.example == "step":
        example_step_by_step(args.video, args.target_lang)
    elif args.example == "transcribe":
        example_transcription_only(args.video)


if __name__ == "__main__":
    main()
