#!/usr/bin/env python3
"""
Benchmark script to measure performance of the dubbing pipeline.

Usage:
    python scripts/benchmark.py video.mp4
"""

import os
import sys
import time
import argparse
from pathlib import Path
import psutil
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def get_memory_usage():
    """Get current memory usage in GB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 3)


def format_time(seconds):
    """Format seconds to human readable."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}m {secs:.1f}s"


def run_benchmark(video_path: str, target_lang: str = "es"):
    """Run benchmark on video."""
    from dubbing.pipeline import DubbingPipeline, PipelineConfig
    from dubbing.audio.extractor import AudioExtractor
    
    print("=" * 60)
    print("Dubbing Pipeline Benchmark")
    print("=" * 60)
    
    # Get video info
    extractor = AudioExtractor()
    video_duration = extractor.get_duration(video_path)
    
    print(f"\nVideo: {video_path}")
    print(f"Duration: {video_duration:.1f}s ({video_duration/60:.1f} min)")
    print(f"Target Language: {target_lang}")
    
    # Get system info
    print(f"\nSystem Info:")
    print(f"  CPU: {psutil.cpu_count()} cores")
    print(f"  RAM: {psutil.virtual_memory().total / (1024**3):.1f} GB")
    
    try:
        import torch
        print(f"  PyTorch: {torch.__version__}")
        print(f"  MPS Available: {torch.backends.mps.is_available()}")
    except ImportError:
        print("  PyTorch: Not installed")
    
    # Run pipeline
    print("\n" + "-" * 60)
    print("Running pipeline...")
    print("-" * 60)
    
    start_memory = get_memory_usage()
    
    config = PipelineConfig(
        hf_token=os.environ.get("HF_TOKEN"),
        apply_lip_sync=False  # Skip lip sync for faster benchmark
    )
    
    pipeline = DubbingPipeline(config=config)
    
    result = pipeline.process(
        video_path=video_path,
        target_language=target_lang,
        output_path=f"benchmark_output_{target_lang}.mp4"
    )
    
    end_memory = get_memory_usage()
    
    # Results
    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    
    if result.success:
        print(f"\n✅ Success!")
        print(f"\nTotal Time: {format_time(result.total_time)}")
        print(f"Processing Speed: {video_duration / result.total_time:.2f}x realtime")
        
        print(f"\nStage Breakdown:")
        for stage, time_taken in result.stage_times.items():
            percentage = (time_taken / result.total_time) * 100
            print(f"  {stage.replace('_', ' ').title():20} {format_time(time_taken):>10} ({percentage:.1f}%)")
        
        print(f"\nMemory Usage:")
        print(f"  Peak Memory: {end_memory:.2f} GB")
        print(f"  Memory Delta: {end_memory - start_memory:.2f} GB")
        
        print(f"\nContent Stats:")
        print(f"  Speakers Detected: {result.num_speakers}")
        print(f"  Video Duration: {video_duration:.1f}s")
        
        # Estimated times for different video lengths
        print(f"\nEstimated Processing Times:")
        for mins in [1, 5, 10, 30, 60]:
            estimated = (mins * 60) / (video_duration / result.total_time)
            print(f"  {mins:2} min video: {format_time(estimated)}")
        
        # Save results
        benchmark_data = {
            "video_path": video_path,
            "video_duration_seconds": video_duration,
            "target_language": target_lang,
            "total_time_seconds": result.total_time,
            "processing_speed_realtime": video_duration / result.total_time,
            "stage_times": result.stage_times,
            "memory_peak_gb": end_memory,
            "num_speakers": result.num_speakers,
            "success": result.success
        }
        
        with open("benchmark_results.json", "w") as f:
            json.dump(benchmark_data, f, indent=2)
        print(f"\nResults saved to: benchmark_results.json")
        
    else:
        print(f"\n❌ Failed: {result.error}")
    
    return result


def main():
    parser = argparse.ArgumentParser(description="Benchmark the dubbing pipeline")
    parser.add_argument("video", help="Path to video file")
    parser.add_argument("--target-lang", "-t", default="es", help="Target language")
    
    args = parser.parse_args()
    
    if not Path(args.video).exists():
        print(f"Error: Video not found: {args.video}")
        sys.exit(1)
    
    if not os.environ.get("HF_TOKEN"):
        print("Error: HF_TOKEN environment variable required")
        sys.exit(1)
    
    run_benchmark(args.video, args.target_lang)


if __name__ == "__main__":
    main()
