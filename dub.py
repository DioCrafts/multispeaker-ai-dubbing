#!/usr/bin/env python3
"""
Pipeline de doblaje con clonación de voz XTTS-v2
=================================================
- Clona la voz real del hablante original
- Mantiene audio de fondo (aplausos, música, ambiente)
- Sincroniza cada segmento con timestamps exactos
- Soporta 17 idiomas

Requisitos:
- Python 3.11 (usar .venv311)
- TTS (Coqui XTTS-v2)
- MLX Whisper
"""
import asyncio
import subprocess
import os
import sys
import time
import tempfile
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Dict
import json

# ============================================================
# CONFIGURACIÓN
# ============================================================

@dataclass
class Segment:
    """Segmento de audio con timestamps."""
    id: int
    start: float
    end: float
    text: str
    speaker: str = "SPEAKER_0"
    translated_text: str = ""

@dataclass  
class VoiceProfile:
    """Perfil de voz para clonación."""
    speaker_id: str
    reference_audio: str
    language: str
    duration: float = 0.0

# ============================================================
# UTILIDADES
# ============================================================

class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

def log_step(step: int, total: int, msg: str):
    print(f"\n{Colors.BOLD}{Colors.CYAN}[{step}/{total}] {msg}{Colors.ENDC}")

def log_ok(msg: str):
    print(f"{Colors.GREEN}✅ {msg}{Colors.ENDC}")

def log_warn(msg: str):
    print(f"{Colors.YELLOW}⚠️  {msg}{Colors.ENDC}")

def log_err(msg: str):
    print(f"{Colors.RED}❌ {msg}{Colors.ENDC}")

def log_info(msg: str):
    print(f"   {Colors.YELLOW}→ {msg}{Colors.ENDC}")


def get_audio_duration(path: str) -> float:
    """Obtener duración de audio."""
    result = subprocess.run([
        'ffprobe', '-v', 'error',
        '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        path
    ], capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except:
        return 0.0


def extract_audio_segment(input_path: str, output_path: str, start: float, end: float):
    """Extraer segmento de audio."""
    duration = end - start
    subprocess.run([
        'ffmpeg', '-y',
        '-i', input_path,
        '-ss', str(start),
        '-t', str(duration),
        '-acodec', 'pcm_s16le',
        '-ar', '22050',  # XTTS usa 22050 Hz
        '-ac', '1',
        output_path
    ], capture_output=True)


# ============================================================
# PASO 1: EXTRACCIÓN Y SEPARACIÓN DE AUDIO
# ============================================================

def extract_audio(video_path: str, output_dir: str) -> tuple[str, float]:
    """Extraer audio completo del video."""
    audio_path = f"{output_dir}/original_audio.wav"
    
    subprocess.run([
        'ffmpeg', '-y', '-i', video_path,
        '-vn', '-acodec', 'pcm_s16le',
        '-ar', '22050', '-ac', '1',
        audio_path
    ], capture_output=True)
    
    duration = get_audio_duration(audio_path)
    return audio_path, duration


def separate_vocals_background(audio_path: str, output_dir: str) -> tuple[str, str]:
    """
    Separar voz del fondo usando Demucs (separación profesional).
    """
    vocals_path = f"{output_dir}/vocals.wav"
    background_path = f"{output_dir}/background.wav"
    
    # Usar Demucs para separación de alta calidad
    try:
        import torch
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
        import torchaudio
        
        log_info("Usando Demucs para separación de audio...")
        
        # Cargar modelo htdemucs (más rápido) o htdemucs_ft (mejor calidad)
        model = get_model('htdemucs')
        model.eval()
        
        # Cargar audio
        wav, sr = torchaudio.load(audio_path)
        
        # Convertir a estéreo si es mono
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        
        # Resamplear a 44100 si es necesario (Demucs requiere 44100)
        if sr != 44100:
            resampler = torchaudio.transforms.Resample(sr, 44100)
            wav = resampler(wav)
        
        # Añadir dimensión de batch
        wav = wav.unsqueeze(0)
        
        # Aplicar modelo
        with torch.no_grad():
            sources = apply_model(model, wav, device='cpu', progress=True)
        
        # sources shape: [1, 4, 2, samples] -> drums, bass, other, vocals
        # Índices: 0=drums, 1=bass, 2=other, 3=vocals
        vocals = sources[0, 3]  # [2, samples]
        background = sources[0, 0] + sources[0, 1] + sources[0, 2]  # drums + bass + other
        
        # Guardar vocals
        torchaudio.save(vocals_path, vocals, 44100)
        
        # Guardar background (todo menos vocals)
        torchaudio.save(background_path, background, 44100)
        
        # Convertir a formato compatible (22050 Hz, mono)
        for path in [vocals_path, background_path]:
            temp_path = path + '.temp.wav'
            subprocess.run([
                'ffmpeg', '-y', '-i', path,
                '-ar', '22050', '-ac', '1',
                temp_path
            ], capture_output=True)
            os.replace(temp_path, path)
        
        log_ok("Separación con Demucs completada")
        return vocals_path, background_path
        
    except Exception as e:
        log_warn(f"Demucs falló: {e}, usando método alternativo")
    
    # Fallback: Método con FFmpeg (menos preciso)
    # Crear silencio para el fondo si no hay otra opción
    subprocess.run([
        'ffmpeg', '-y', '-i', audio_path,
        '-af', 'highpass=f=200,lowpass=f=4000',
        '-ar', '22050', '-ac', '1',
        vocals_path
    ], capture_output=True)
    
    # Para el fondo, intentar invertir fase y mezclar (técnica center-cancel)
    subprocess.run([
        'ffmpeg', '-y', '-i', audio_path,
        '-af', 'pan=stereo|c0=c0|c1=c0,stereotools=mlev=0.015625',
        '-ar', '22050', '-ac', '1',
        background_path
    ], capture_output=True)
    
    return vocals_path, background_path


# ============================================================
# PASO 2: TRANSCRIPCIÓN CON TIMESTAMPS
# ============================================================

def transcribe_with_timestamps(audio_path: str, language: str = "en") -> List[Segment]:
    """Transcribir con timestamps usando MLX Whisper."""
    import mlx_whisper
    
    result = mlx_whisper.transcribe(
        audio_path,
        path_or_hf_repo='mlx-community/whisper-tiny',
        language=language,
        word_timestamps=True
    )
    
    segments = []
    for i, seg in enumerate(result.get('segments', [])):
        segments.append(Segment(
            id=i,
            start=seg['start'],
            end=seg['end'],
            text=seg['text'].strip()
        ))
    
    return segments


# ============================================================
# PASO 3: TRADUCCIÓN
# ============================================================

def translate_segments(segments: List[Segment], target_lang: str) -> List[Segment]:
    """Traducir cada segmento."""
    from deep_translator import GoogleTranslator
    
    translator = GoogleTranslator(source='auto', target=target_lang)
    
    for seg in segments:
        if seg.text:
            try:
                seg.translated_text = translator.translate(seg.text)
            except Exception as e:
                log_warn(f"Error traduciendo: {e}")
                seg.translated_text = seg.text
    
    return segments


# ============================================================
# PASO 4: EXTRACCIÓN DE MUESTRAS DE VOZ PARA CLONACIÓN
# ============================================================

def extract_voice_samples(
    audio_path: str,
    segments: List[Segment],
    output_dir: str,
    min_duration: float = 6.0
) -> Dict[str, VoiceProfile]:
    """
    Extraer muestras de voz de al menos 6 segundos para clonación.
    XTTS necesita mínimo 6 segundos de referencia.
    """
    samples_dir = Path(output_dir) / "voice_samples"
    samples_dir.mkdir(exist_ok=True)
    
    voice_profiles = {}
    speaker_id = "SPEAKER_0"
    
    # Buscar segmentos que sumen al menos 6 segundos
    total_duration = 0
    selected_segments = []
    
    for seg in segments:
        seg_duration = seg.end - seg.start
        if seg_duration >= 1.0:
            selected_segments.append(seg)
            total_duration += seg_duration
            if total_duration >= min_duration:
                break
    
    if total_duration < min_duration:
        log_warn(f"Solo {total_duration:.1f}s de audio, mínimo recomendado: {min_duration}s")
    
    reference_path = str(samples_dir / f"{speaker_id}_reference.wav")
    
    if len(selected_segments) == 1:
        # Solo un segmento
        seg = selected_segments[0]
        extract_audio_segment(audio_path, reference_path, seg.start, seg.end)
    else:
        # Múltiples segmentos: extraer rango continuo para simplicidad
        start_time = selected_segments[0].start
        end_time = selected_segments[-1].end
        
        # Extraer directamente el rango
        subprocess.run([
            'ffmpeg', '-y',
            '-i', audio_path,
            '-ss', str(start_time),
            '-t', str(end_time - start_time),
            '-acodec', 'pcm_s16le',
            '-ar', '22050',
            '-ac', '1',
            reference_path
        ], capture_output=True)
    
    # Verificar que se creó el archivo
    if not os.path.exists(reference_path) or os.path.getsize(reference_path) < 1000:
        log_warn("No se pudo crear muestra, usando audio completo")
        # Fallback: usar los primeros 10 segundos del audio original
        subprocess.run([
            'ffmpeg', '-y',
            '-i', audio_path,
            '-t', '10',
            '-acodec', 'pcm_s16le',
            '-ar', '22050',
            '-ac', '1',
            reference_path
        ], capture_output=True)
    
    voice_profiles[speaker_id] = VoiceProfile(
        speaker_id=speaker_id,
        reference_audio=reference_path,
        language="en",
        duration=total_duration
    )
    
    return voice_profiles


# ============================================================
# PASO 5: SÍNTESIS CON CLONACIÓN DE VOZ (XTTS-v2)
# ============================================================

class VoiceCloner:
    """Clonador de voz usando XTTS-v2."""
    
    def __init__(self, device: str = "cpu"):
        from TTS.api import TTS
        
        log_info("Cargando modelo XTTS-v2 (primera vez descarga ~1.5GB)...")
        self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=False)
        self.device = device
        
        self.supported_languages = [
            'en', 'es', 'fr', 'de', 'it', 'pt', 'pl', 'tr', 'ru',
            'nl', 'cs', 'ar', 'zh-cn', 'ja', 'hu', 'ko', 'hi'
        ]
    
    def synthesize(
        self,
        text: str,
        reference_audio: str,
        output_path: str,
        language: str = "es"
    ) -> str:
        """
        Sintetizar texto con la voz clonada.
        
        Args:
            text: Texto a sintetizar
            reference_audio: Audio de referencia (mínimo 6s)
            output_path: Ruta de salida
            language: Idioma del texto (es, en, fr, etc.)
        """
        # Mapear códigos de idioma
        lang_map = {
            'es': 'es',
            'en': 'en', 
            'fr': 'fr',
            'de': 'de',
            'it': 'it',
            'pt': 'pt',
            'ja': 'ja',
            'zh': 'zh-cn',
            'ko': 'ko',
            'ru': 'ru',
            'ar': 'ar',
            'hi': 'hi'
        }
        
        tts_lang = lang_map.get(language, language)
        
        if tts_lang not in self.supported_languages:
            log_warn(f"Idioma {tts_lang} no soportado, usando 'es'")
            tts_lang = 'es'
        
        self.tts.tts_to_file(
            text=text,
            speaker_wav=reference_audio,
            language=tts_lang,
            file_path=output_path
        )
        
        return output_path


def synthesize_segments_with_cloning(
    segments: List[Segment],
    voice_profiles: Dict[str, VoiceProfile],
    output_dir: str,
    target_lang: str,
    cloner: VoiceCloner
) -> List[dict]:
    """Sintetizar todos los segmentos con voz clonada."""
    
    segment_audios = []
    
    # Usar el primer (y por ahora único) perfil de voz
    voice_profile = list(voice_profiles.values())[0]
    
    for seg in segments:
        if not seg.translated_text:
            continue
        
        segment_path = f"{output_dir}/segment_{seg.id:03d}.wav"
        target_duration = seg.end - seg.start
        
        # Sintetizar con voz clonada
        cloner.synthesize(
            text=seg.translated_text,
            reference_audio=voice_profile.reference_audio,
            output_path=segment_path,
            language=target_lang
        )
        
        # Ajustar velocidad si es necesario
        generated_duration = get_audio_duration(segment_path)
        
        if generated_duration > 0 and target_duration > 0:
            speed_factor = generated_duration / target_duration
            
            # Solo ajustar si la diferencia es significativa
            if speed_factor > 1.15 or speed_factor < 0.85:
                speed_factor = max(0.5, min(2.0, speed_factor))
                
                adjusted_path = segment_path.replace('.wav', '_adjusted.wav')
                subprocess.run([
                    'ffmpeg', '-y', '-i', segment_path,
                    '-af', f'atempo={speed_factor:.2f}',
                    '-ar', '22050',
                    adjusted_path
                ], capture_output=True)
                
                if os.path.exists(adjusted_path):
                    os.replace(adjusted_path, segment_path)
        
        segment_audios.append({
            'path': segment_path,
            'start': seg.start,
            'end': seg.end,
            'duration': target_duration
        })
        
        log_info(f"Segmento {seg.id}: {seg.translated_text[:40]}...")
    
    return segment_audios


# ============================================================
# PASO 6: MEZCLA FINAL
# ============================================================

def create_final_audio(
    segment_audios: List[dict],
    background_audio: str,
    total_duration: float,
    output_path: str
) -> str:
    """
    Crear audio final:
    1. Posicionar cada segmento de voz traducida en su timestamp
    2. Mezclar con el audio de fondo (aplausos, música, etc.)
    
    NO incluye la voz original - solo voz traducida + fondo.
    """
    
    # Crear silencio base con la duración total
    silence_path = output_path.replace('.wav', '_silence.wav')
    subprocess.run([
        'ffmpeg', '-y',
        '-f', 'lavfi', '-i', f'anullsrc=r=22050:cl=mono:d={total_duration}',
        '-acodec', 'pcm_s16le',
        silence_path
    ], capture_output=True)
    
    # Construir filtro complejo para posicionar cada segmento
    inputs = ['-i', silence_path]
    filter_parts = []
    valid_segments = 0
    
    for i, seg_info in enumerate(segment_audios):
        if os.path.exists(seg_info['path']) and os.path.getsize(seg_info['path']) > 100:
            inputs.extend(['-i', seg_info['path']])
            delay_ms = int(seg_info['start'] * 1000)
            valid_segments += 1
            filter_parts.append(f"[{valid_segments}:a]adelay={delay_ms}|{delay_ms}[s{i}]")
    
    if not filter_parts:
        log_warn("No hay segmentos para mezclar")
        return background_audio
    
    # Mezclar todos los segmentos de voz sobre el silencio
    n_segments = len(filter_parts)
    mix_inputs = "".join([f"[s{i}]" for i in range(n_segments)])
    filter_parts.append(f"[0:a]{mix_inputs}amix=inputs={n_segments + 1}:duration=first:normalize=0[voice]")
    
    filter_complex = ";".join(filter_parts)
    
    voice_only_path = output_path.replace('.wav', '_voice_only.wav')
    
    cmd = ['ffmpeg', '-y'] + inputs + [
        '-filter_complex', filter_complex,
        '-map', '[voice]',
        '-acodec', 'pcm_s16le', '-ar', '22050',
        voice_only_path
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if not os.path.exists(voice_only_path):
        log_warn(f"Error creando pista de voz")
        # Fallback: concatenar segmentos
        if segment_audios:
            subprocess.run(['cp', segment_audios[0]['path'], voice_only_path], capture_output=True)
    
    # Ahora mezclar: VOZ TRADUCIDA + FONDO (sin voz original)
    if os.path.exists(voice_only_path) and os.path.exists(background_audio):
        # La voz traducida tiene prioridad (volumen 1.0)
        # El fondo tiene volumen más bajo (0.5) para no interferir
        subprocess.run([
            'ffmpeg', '-y',
            '-i', voice_only_path,
            '-i', background_audio,
            '-filter_complex', 
            '[0:a]volume=1.2[voice];[1:a]volume=0.6[bg];[voice][bg]amix=inputs=2:duration=first:dropout_transition=0[out]',
            '-map', '[out]',
            '-acodec', 'pcm_s16le', '-ar', '22050',
            output_path
        ], capture_output=True)
        log_ok("Audio mezclado: voz traducida + fondo")
    elif os.path.exists(voice_only_path):
        os.replace(voice_only_path, output_path)
        log_warn("Solo voz traducida (sin fondo)")
    
    # Limpiar temporales
    for f in [silence_path, voice_only_path]:
        if os.path.exists(f):
            try:
                os.remove(f)
            except:
                pass
    
    return output_path


def create_final_video(video_path: str, audio_path: str, output_path: str) -> str:
    """Combinar video con audio doblado."""
    subprocess.run([
        'ffmpeg', '-y',
        '-i', video_path,
        '-i', audio_path,
        '-c:v', 'copy',
        '-c:a', 'aac', '-b:a', '192k',
        '-map', '0:v:0',
        '-map', '1:a:0',
        output_path
    ], capture_output=True)
    
    return output_path


# ============================================================
# PIPELINE PRINCIPAL
# ============================================================

def run_dubbing_pipeline(
    video_path: str,
    target_lang: str = "es",
    source_lang: str = "en",
    output_dir: str = "output_v3"
) -> str:
    """
    Pipeline completo de doblaje con clonación de voz.
    """
    print(f"\n{Colors.BOLD}{'='*60}")
    print(f"🎬 PIPELINE DE DOBLAJE CON CLONACIÓN DE VOZ (XTTS-v2)")
    print(f"{'='*60}{Colors.ENDC}")
    
    start_time = time.time()
    Path(output_dir).mkdir(exist_ok=True)
    base_name = Path(video_path).stem
    
    total_steps = 7
    
    # ─────────────────────────────────────────────────────────
    # PASO 1: Extraer audio
    # ─────────────────────────────────────────────────────────
    log_step(1, total_steps, "Extracción de audio")
    audio_path, total_duration = extract_audio(video_path, output_dir)
    log_ok(f"Audio extraído ({total_duration:.1f}s)")
    
    # ─────────────────────────────────────────────────────────
    # PASO 2: Separar voz de fondo
    # ─────────────────────────────────────────────────────────
    log_step(2, total_steps, "Separación voz/fondo")
    vocals_path, background_path = separate_vocals_background(audio_path, output_dir)
    log_ok("Audio separado")
    
    # ─────────────────────────────────────────────────────────
    # PASO 3: Transcribir con timestamps
    # ─────────────────────────────────────────────────────────
    log_step(3, total_steps, "Transcripción")
    segments = transcribe_with_timestamps(audio_path, source_lang)
    log_ok(f"{len(segments)} segmentos detectados")
    
    for seg in segments[:3]:
        log_info(f"[{seg.start:.1f}s-{seg.end:.1f}s] {seg.text[:50]}...")
    
    # ─────────────────────────────────────────────────────────
    # PASO 4: Traducir
    # ─────────────────────────────────────────────────────────
    log_step(4, total_steps, f"Traducción → {target_lang.upper()}")
    segments = translate_segments(segments, target_lang)
    log_ok("Traducción completada")
    
    # ─────────────────────────────────────────────────────────
    # PASO 5: Extraer muestras de voz para clonación
    # ─────────────────────────────────────────────────────────
    log_step(5, total_steps, "Extracción de perfil de voz")
    voice_profiles = extract_voice_samples(audio_path, segments, output_dir)
    
    for speaker, profile in voice_profiles.items():
        log_ok(f"Perfil '{speaker}': {profile.duration:.1f}s de referencia")
    
    # ─────────────────────────────────────────────────────────
    # PASO 6: Sintetizar con voz clonada
    # ─────────────────────────────────────────────────────────
    log_step(6, total_steps, "Síntesis con clonación de voz (XTTS-v2)")
    
    cloner = VoiceCloner()
    log_ok("Modelo XTTS-v2 cargado")
    
    segment_audios = synthesize_segments_with_cloning(
        segments, voice_profiles, output_dir, target_lang, cloner
    )
    log_ok(f"{len(segment_audios)} segmentos sintetizados")
    
    # ─────────────────────────────────────────────────────────
    # PASO 7: Mezcla final
    # ─────────────────────────────────────────────────────────
    log_step(7, total_steps, "Mezcla y creación de video final")
    
    dubbed_audio = f"{output_dir}/{base_name}_dubbed_audio.wav"
    create_final_audio(segment_audios, background_path, total_duration, dubbed_audio)
    
    output_video = f"{output_dir}/{base_name}_dubbed_{target_lang}.mp4"
    create_final_video(video_path, dubbed_audio, output_video)
    
    if os.path.exists(output_video):
        size_mb = os.path.getsize(output_video) / 1024 / 1024
        log_ok(f"Video creado: {output_video}")
        log_info(f"Tamaño: {size_mb:.2f} MB")
    
    # ─────────────────────────────────────────────────────────
    # RESUMEN
    # ─────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    
    print(f"\n{Colors.BOLD}{'='*60}")
    print(f"🎉 ¡DOBLAJE CON CLONACIÓN COMPLETADO!")
    print(f"{'='*60}{Colors.ENDC}")
    print(f"\n{Colors.GREEN}⏱️  Tiempo: {elapsed:.1f}s{Colors.ENDC}")
    print(f"{Colors.GREEN}📺 Video: {output_video}{Colors.ENDC}")
    print(f"\n{Colors.CYAN}▶️  Reproducir:{Colors.ENDC}")
    print(f"   open {output_video}")
    
    return output_video


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Doblaje con clonación de voz XTTS-v2')
    parser.add_argument('video', nargs='?', default='test_videos/interview_30s.mp4')
    parser.add_argument('-l', '--lang', default='es', help='Idioma destino')
    parser.add_argument('-s', '--source', default='en', help='Idioma origen')
    parser.add_argument('-o', '--output', default='output_v3')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        log_err(f"Video no encontrado: {args.video}")
        sys.exit(1)
    
    run_dubbing_pipeline(
        video_path=args.video,
        target_lang=args.lang,
        source_lang=args.source,
        output_dir=args.output
    )


if __name__ == "__main__":
    main()
