"""
Command Line Interface for the dubbing pipeline.
"""

import os
import sys
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich import print as rprint

from dubbing.pipeline import DubbingPipeline, PipelineConfig
from dubbing.config import Config, load_config, create_default_config
from dubbing.translation.base import TTS_LANGUAGES, LANGUAGE_CODES

# Create Typer app
app = typer.Typer(
    name="dubbing",
    help="🎬 Automatic Video Dubbing with AI - Voice Cloning & Lip Sync",
    add_completion=False
)

console = Console()

# Configure logging
def setup_logging(level: str = "INFO"):
    """Setup rich logging."""
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)]
    )


@app.command()
def process(
    video_path: str = typer.Argument(..., help="Path to input video file"),
    target_lang: str = typer.Option("es", "--target-lang", "-t", help="Target language code"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output video path"),
    source_lang: Optional[str] = typer.Option(None, "--source-lang", "-s", help="Source language (auto-detect if not set)"),
    speakers: Optional[int] = typer.Option(None, "--speakers", "-n", help="Number of speakers (auto-detect if not set)"),
    no_lipsync: bool = typer.Option(False, "--no-lipsync", help="Disable lip synchronization"),
    config_path: Optional[str] = typer.Option(None, "--config", "-c", help="Path to config file"),
    hf_token: Optional[str] = typer.Option(None, "--hf-token", envvar="HF_TOKEN", help="HuggingFace token"),
    translation_provider: str = typer.Option("nllb", "--translation", help="Translation provider (nllb, deepl, openai, google)"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
):
    """
    🎬 Process a video file for dubbing.
    
    This command runs the complete dubbing pipeline:
    1. Extract audio from video
    2. Diarize speakers
    3. Transcribe audio
    4. Translate to target language
    5. Clone voices and synthesize
    6. Apply lip sync
    
    Example:
        dubbing process video.mp4 --target-lang es --output video_es.mp4
    """
    setup_logging("DEBUG" if verbose else "INFO")
    
    # Validate input
    if not Path(video_path).exists():
        console.print(f"[red]Error:[/red] Video file not found: {video_path}")
        raise typer.Exit(1)
    
    # Check language support
    if target_lang not in TTS_LANGUAGES:
        console.print(f"[yellow]Warning:[/yellow] Language '{target_lang}' may not be fully supported for TTS")
        console.print(f"Supported languages: {', '.join(TTS_LANGUAGES)}")
    
    # Load or create config
    if config_path and Path(config_path).exists():
        config = load_config(config_path)
    else:
        config = Config()
    
    # Override with CLI options
    if hf_token:
        config.hf_token = hf_token
    
    config.translation.provider = translation_provider
    config.lipsync.enabled = not no_lipsync
    
    # Check HF token
    if not config.hf_token:
        console.print("[red]Error:[/red] HuggingFace token required for speaker diarization")
        console.print("Set HF_TOKEN environment variable or use --hf-token option")
        console.print("Get token at: https://huggingface.co/settings/tokens")
        raise typer.Exit(1)
    
    # Create pipeline config
    pipeline_config = PipelineConfig(
        hf_token=config.hf_token,
        device=config.device,
        whisper_model=config.transcription.model,
        source_language=source_lang,
        min_speakers=config.diarization.min_speakers,
        max_speakers=config.diarization.max_speakers,
        translation_provider=config.translation.provider,
        translation_model=config.translation.model,
        translation_api_key=config.translation.api_key,
        tts_model=config.tts.model,
        speaker_sample_duration=config.tts.sample_duration,
        lipsync_quality=config.lipsync.quality,
        output_dir=config.paths.output_dir,
        temp_dir=config.paths.temp_dir,
        cache_dir=config.paths.cache_dir,
        weights_dir=config.paths.weights_dir,
        apply_lip_sync=config.lipsync.enabled,
        adjust_audio_speed=config.tts.adjust_speed,
        preprocess_audio=config.preprocess_audio
    )
    
    console.print(f"\n[bold blue]🎬 Video Dubbing Pipeline[/bold blue]")
    console.print(f"Input: {video_path}")
    console.print(f"Target Language: {target_lang}")
    console.print(f"Lip Sync: {'Enabled' if pipeline_config.apply_lip_sync else 'Disabled'}")
    console.print()
    
    # Initialize and run pipeline
    try:
        pipeline = DubbingPipeline(config=pipeline_config)
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Processing video...", total=None)
            
            result = pipeline.process(
                video_path=video_path,
                target_language=target_lang,
                output_path=output,
                source_language=source_lang,
                num_speakers=speakers
            )
            
            progress.update(task, completed=True)
        
        if result.success:
            console.print(f"\n[green]✅ Success![/green]")
            console.print(f"Output: {result.output_path}")
            console.print(f"Total time: {result.total_time:.1f}s")
            console.print(f"Speakers detected: {result.num_speakers}")
            
            # Show timing breakdown
            if verbose and result.stage_times:
                table = Table(title="Stage Timing")
                table.add_column("Stage", style="cyan")
                table.add_column("Time", style="green")
                
                for stage, time in result.stage_times.items():
                    table.add_row(stage.replace("_", " ").title(), f"{time:.1f}s")
                
                console.print(table)
        else:
            console.print(f"\n[red]❌ Failed:[/red] {result.error}")
            raise typer.Exit(1)
            
    except Exception as e:
        console.print(f"\n[red]Error:[/red] {e}")
        if verbose:
            console.print_exception()
        raise typer.Exit(1)


@app.command()
def transcribe(
    video_path: str = typer.Argument(..., help="Path to input video file"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output JSON path"),
    language: Optional[str] = typer.Option(None, "--language", "-l", help="Language code (auto-detect if not set)"),
    model: str = typer.Option("large-v3-turbo", "--model", "-m", help="Whisper model to use"),
):
    """
    📝 Transcribe a video file.
    
    Extract and transcribe audio from video without translation or dubbing.
    
    Example:
        dubbing transcribe video.mp4 --output transcript.json
    """
    setup_logging()
    
    if not Path(video_path).exists():
        console.print(f"[red]Error:[/red] Video file not found: {video_path}")
        raise typer.Exit(1)
    
    from dubbing.audio.extractor import AudioExtractor
    from dubbing.transcription.whisper_mlx import Transcriber
    import json
    
    try:
        console.print(f"[bold]📝 Transcribing:[/bold] {video_path}")
        
        # Extract audio
        extractor = AudioExtractor()
        audio_path = extractor.extract(video_path)
        
        # Transcribe
        transcriber = Transcriber(model_name=model, language=language)
        result = transcriber.process(audio_path)
        
        console.print(f"\n[green]✅ Transcription complete[/green]")
        console.print(f"Language: {result.language}")
        console.print(f"Segments: {len(result.segments)}")
        
        # Show text preview
        console.print(f"\n[bold]Preview:[/bold]")
        preview = result.text[:500] + "..." if len(result.text) > 500 else result.text
        console.print(preview)
        
        # Save if output specified
        if output:
            with open(output, "w", encoding="utf-8") as f:
                json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
            console.print(f"\nSaved to: {output}")
        
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)


@app.command()
def diarize(
    video_path: str = typer.Argument(..., help="Path to input video file"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output JSON path"),
    speakers: Optional[int] = typer.Option(None, "--speakers", "-n", help="Number of speakers"),
    hf_token: Optional[str] = typer.Option(None, "--hf-token", envvar="HF_TOKEN", help="HuggingFace token"),
):
    """
    🎙️ Diarize speakers in a video.
    
    Identify and separate different speakers in the audio.
    
    Example:
        dubbing diarize video.mp4 --output speakers.json
    """
    setup_logging()
    
    if not Path(video_path).exists():
        console.print(f"[red]Error:[/red] Video file not found: {video_path}")
        raise typer.Exit(1)
    
    hf_token = hf_token or os.environ.get("HF_TOKEN")
    if not hf_token:
        console.print("[red]Error:[/red] HuggingFace token required")
        raise typer.Exit(1)
    
    from dubbing.audio.extractor import AudioExtractor
    from dubbing.diarization.pyannote import Diarizer
    import json
    
    try:
        console.print(f"[bold]🎙️ Diarizing:[/bold] {video_path}")
        
        # Extract audio
        extractor = AudioExtractor()
        audio_path = extractor.extract(video_path)
        
        # Diarize
        diarizer = Diarizer(hf_token=hf_token)
        result = diarizer.process(audio_path, num_speakers=speakers)
        
        console.print(f"\n[green]✅ Diarization complete[/green]")
        console.print(f"Speakers detected: {result.num_speakers}")
        console.print(f"Segments: {len(result.segments)}")
        
        # Show speaker breakdown
        table = Table(title="Speakers")
        table.add_column("Speaker", style="cyan")
        table.add_column("Speaking Time", style="green")
        table.add_column("Segments", style="yellow")
        
        for speaker in result.speakers:
            duration = result.get_speaker_duration(speaker)
            segments = len(result.get_speaker_segments(speaker))
            table.add_row(speaker, f"{duration:.1f}s", str(segments))
        
        console.print(table)
        
        # Save if output specified
        if output:
            with open(output, "w", encoding="utf-8") as f:
                json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
            console.print(f"\nSaved to: {output}")
        
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)


@app.command()
def languages():
    """
    🌍 Show supported languages.
    
    Display all languages supported for TTS and translation.
    """
    console.print("\n[bold]🌍 Supported Languages[/bold]\n")
    
    # TTS Languages
    console.print("[bold cyan]TTS (Voice Cloning) Languages:[/bold cyan]")
    tts_table = Table(show_header=False, box=None)
    tts_table.add_column("Languages")
    
    lang_names = {
        "en": "English", "es": "Spanish", "fr": "French", "de": "German",
        "it": "Italian", "pt": "Portuguese", "pl": "Polish", "tr": "Turkish",
        "ru": "Russian", "nl": "Dutch", "cs": "Czech", "ar": "Arabic",
        "zh": "Chinese", "ja": "Japanese", "hu": "Hungarian", "ko": "Korean",
        "hi": "Hindi"
    }
    
    langs = [f"{code}: {lang_names.get(code, code)}" for code in TTS_LANGUAGES]
    tts_table.add_row(", ".join(langs))
    console.print(tts_table)
    
    # Translation Languages
    console.print("\n[bold cyan]Translation Languages (NLLB):[/bold cyan]")
    console.print("200+ languages supported. Common codes:")
    
    trans_table = Table(show_header=True)
    trans_table.add_column("Code", style="cyan")
    trans_table.add_column("Language", style="green")
    trans_table.add_column("NLLB Code", style="yellow")
    
    common_langs = ["en", "es", "fr", "de", "it", "pt", "ru", "zh", "ja", "ko", "ar", "hi"]
    for code in common_langs:
        nllb_code = LANGUAGE_CODES.get(code, "N/A")
        trans_table.add_row(code, lang_names.get(code, code), nllb_code)
    
    console.print(trans_table)


@app.command()
def init():
    """
    ⚙️ Initialize configuration.
    
    Create default configuration file and directories.
    """
    console.print("[bold]⚙️ Initializing project...[/bold]\n")
    
    # Create directories
    dirs = ["config", "output", "temp", "cache", "weights", "samples"]
    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)
        console.print(f"  Created: {dir_name}/")
    
    # Create default config
    config_path = "config/config.yaml"
    if not Path(config_path).exists():
        create_default_config(config_path)
        console.print(f"  Created: {config_path}")
    else:
        console.print(f"  Exists: {config_path}")
    
    # Create .env template
    env_path = ".env"
    if not Path(env_path).exists():
        with open(env_path, "w") as f:
            f.write("# Environment Variables\n")
            f.write("HF_TOKEN=your_huggingface_token_here\n")
            f.write("DEEPL_API_KEY=\n")
            f.write("OPENAI_API_KEY=\n")
        console.print(f"  Created: {env_path}")
    
    console.print("\n[green]✅ Initialization complete![/green]")
    console.print("\nNext steps:")
    console.print("1. Edit .env and add your HuggingFace token")
    console.print("2. Optionally edit config/config.yaml")
    console.print("3. Run: dubbing process video.mp4 --target-lang es")


@app.command()
def download_models():
    """
    📥 Download required model weights.
    
    Download Wav2Lip and other model weights.
    """
    console.print("[bold]📥 Downloading models...[/bold]\n")
    
    from dubbing.lipsync.wav2lip import LipSyncer
    
    lip_syncer = LipSyncer()
    success = lip_syncer.download_models()
    
    if success:
        console.print("[green]✅ Models downloaded successfully![/green]")
    else:
        console.print("[yellow]⚠️ Some models may need manual download[/yellow]")
        console.print("See README.md for instructions")


@app.command()
def info():
    """
    ℹ️ Show system information.
    
    Display system info and installed components.
    """
    import platform
    
    console.print("\n[bold]ℹ️ System Information[/bold]\n")
    
    table = Table(show_header=False)
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Python", platform.python_version())
    table.add_row("OS", f"{platform.system()} {platform.release()}")
    table.add_row("Machine", platform.machine())
    
    # Check components
    components = []
    
    try:
        import mlx_whisper
        components.append(("MLX Whisper", "✅"))
    except ImportError:
        components.append(("MLX Whisper", "❌"))
    
    try:
        import pyannote.audio
        components.append(("PyAnnote", "✅"))
    except ImportError:
        components.append(("PyAnnote", "❌"))
    
    try:
        import TTS
        components.append(("Coqui TTS", "✅"))
    except ImportError:
        components.append(("Coqui TTS", "❌"))
    
    try:
        import torch
        table.add_row("PyTorch", torch.__version__)
        table.add_row("MPS Available", "✅" if torch.backends.mps.is_available() else "❌")
    except ImportError:
        table.add_row("PyTorch", "❌ Not installed")
    
    console.print(table)
    
    console.print("\n[bold]Components:[/bold]")
    for name, status in components:
        console.print(f"  {status} {name}")


def main():
    """Entry point for CLI."""
    app()


if __name__ == "__main__":
    main()
