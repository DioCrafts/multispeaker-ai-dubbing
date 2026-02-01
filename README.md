# 🎬 Multispeaker AI Dubbing

Sistema de Doblaje Automático de Vídeo con IA, Clonación de Voz y Preservación del Audio de Fondo, optimizado para **Apple Silicon (M4 Pro)**.

![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Platform](https://img.shields.io/badge/platform-macOS%20(Apple%20Silicon)-lightgrey)

## ✨ Características

- 🎵 **Separación de Audio**: Aísla voz del fondo (música, aplausos) con Demucs
- 📝 **Transcripción Precisa**: Usa MLX Whisper optimizado para Apple Silicon
- 🌍 **Traducción Multilingüe**: Soporte para múltiples idiomas
- 🗣️ **Clonación de Voz Real**: Mantiene las voces originales con Coqui XTTS-v2
- ⏱️ **Sincronización Perfecta**: Audio doblado sincronizado con timestamps originales
- 🔊 **Preservación del Fondo**: Mantiene música, aplausos y sonidos ambiente
- ⚡ **Optimizado para M4 Pro**: Aprovecha MLX y Metal GPU

## 📋 Pipeline

```
Vídeo Original
    ↓
1. Extracción de Audio → FFmpeg
    ↓
2. Separación Voz/Fondo → Demucs (IA)
    ↓
3. Transcripción con Timestamps → MLX Whisper
    ↓
4. Traducción → Google/DeepL/NLLB
    ↓
5. Clonación de Voz → Coqui XTTS-v2
    ↓
6. Mezcla: Voz Traducida + Fondo Original
    ↓
Vídeo Doblado Final
```

## 🚀 Instalación Rápida

### Requisitos Previos

- macOS con Apple Silicon (M1/M2/M3/M4)
- Python 3.11 (recomendado)
- FFmpeg instalado (`brew install ffmpeg`)

### Instalación

```bash
# 1. Clonar repositorio
git clone https://github.com/yourusername/multispeaker-ai-dubbing.git
cd multispeaker-ai-dubbing

# 2. Crear entorno virtual con Python 3.11
python3.11 -m venv .venv311
source .venv311/bin/activate

# 3. Instalar dependencias
pip install --upgrade pip
pip install -r requirements.txt

# O instalar con pip editable (desarrollo)
pip install -e ".[all]"
```

## 🎬 Uso Rápido

```bash
# Activar entorno
source .venv311/bin/activate

# Doblar video a español
python dub.py mi_video.mp4 -l es

# Doblar a francés
python dub.py mi_video.mp4 -l fr

# Especificar directorio de salida
python dub.py mi_video.mp4 -l es -o output/
```

### Idiomas Soportados

| Código | Idioma | Código | Idioma |
|--------|--------|--------|--------|
| es | Español | ja | Japonés |
| en | Inglés | ko | Coreano |
| fr | Francés | ru | Ruso |
| de | Alemán | ar | Árabe |
| it | Italiano | hi | Hindi |
| pt | Portugués | zh | Chino |

## 📁 Estructura del Proyecto

```
multispeaker-ai-dubbing/
├── dub.py                     # ⭐ Script principal
├── requirements.txt           # Dependencias
├── pyproject.toml             # Configuración del proyecto
├── src/dubbing/
│   └── audio/
│       └── separator.py       # Separación con Demucs
├── config/
│   └── config.yaml            # Configuración opcional
├── test_videos/               # Videos de prueba
└── .venv311/                  # Entorno virtual Python 3.11
```

## 📖 Uso Detallado

### Comando Principal

```bash
# Sintaxis básica
python dub.py <video> -l <idioma> [-o <directorio_salida>]

# Ejemplos
python dub.py entrevista.mp4 -l es              # → output/entrevista_dubbed_es.mp4
python dub.py pelicula.mp4 -l fr -o doblajes/   # → doblajes/pelicula_dubbed_fr.mp4
```

### Lo que hace el pipeline:

1. **Extrae audio** del video con FFmpeg
2. **Separa voz del fondo** (música, aplausos) con Demucs
3. **Transcribe** con timestamps usando MLX Whisper
4. **Traduce** al idioma destino con Google Translate
5. **Clona la voz** original con Coqui XTTS-v2
6. **Mezcla** voz traducida + audio de fondo
7. **Genera** video final con audio doblado

### Python API (Avanzado)

```python
# Importar desde el script principal
import sys
sys.path.insert(0, '.')
from dub import run_dubbing_pipeline

# Ejecutar pipeline
result = run_dubbing_pipeline(
    video_path="input.mp4",
    target_lang="es",
    output_dir="output"
)
print(f"Video doblado: {result}")
```

### Clases Disponibles

```python
from dub import (
    VoiceCloner,           # Clonación con XTTS-v2
    separate_vocals_background,  # Separación con Demucs
)
```

## ⚙️ Dependencias Principales

| Paquete | Versión | Uso |
|---------|---------|-----|
| torch | 2.2.0 | Backend ML |
| TTS | ≥0.22.0 | Coqui XTTS-v2 |
| demucs | ≥4.0.0 | Separación audio |
| mlx-whisper | ≥0.4.0 | Transcripción |
| deep-translator | ≥1.11.0 | Traducción |
| transformers | 4.40.0 | Modelos NLP |

> ⚠️ **Importante**: Python 3.11 es requerido. Python 3.12+ no es compatible con Coqui TTS.

## 📊 Rendimiento (M4 Pro)

| Etapa | Video 30s | Video 5 min |
|-------|-----------|-------------|
| Separación (Demucs) | ~11s | ~2 min |
| Transcripción (MLX) | ~1s | ~15s |
| Traducción | instant | ~5s |
| Síntesis (XTTS-v2) | ~12s | ~3 min |
| **TOTAL** | **~42s** | **~6 min** |

## 🌍 Idiomas Soportados por XTTS-v2

17 idiomas con clonación de voz:

| Código | Idioma | Código | Idioma |
|--------|--------|--------|--------|
| en | English | pl | Polski |
| es | Español | tr | Türkçe |
| fr | Français | ru | Русский |
| de | Deutsch | nl | Nederlands |
| it | Italiano | cs | Čeština |
| pt | Português | ar | العربية |
| zh-cn | 中文 | ja | 日本語 |
| ko | 한국어 | hi | हिन्दी |
| hu | Magyar | | |

## 🔧 Troubleshooting

### Error: "Python 3.12+ no soportado"
```bash
# Instalar Python 3.11
brew install python@3.11
python3.11 -m venv .venv311
source .venv311/bin/activate
```

### Error: torch/transformers incompatible
```bash
# Usar versiones específicas probadas
pip install torch==2.2.0 transformers==4.40.0
```

### Primera ejecución lenta
La primera vez descarga modelos (~2GB total):
- XTTS-v2: ~1.5GB
- Demucs htdemucs: ~80MB
- Whisper tiny: ~75MB

### Error: "MPS not available"
```bash
# Verificar soporte Metal
python -c "import torch; print(torch.backends.mps.is_available())"
```

## 🚀 Próximas Mejoras

- [ ] **Multi-speaker**: Diarización con PyAnnote para múltiples locutores
- [ ] **Lip sync**: Sincronización labial con Wav2Lip
- [ ] **API REST**: Servicio web con FastAPI
- [ ] **GPU acceleration**: Optimización MPS para XTTS

## 📁 Estructura Completa

```
multispeaker-ai-dubbing/
├── dub.py                     # ⭐ Script principal de doblaje
├── requirements.txt           # Dependencias pip
├── pyproject.toml             # Configuración del proyecto
├── README.md                  # Esta documentación
├── LICENSE                    # Licencia MIT
├── .env.example               # Variables de entorno ejemplo
├── src/dubbing/
│   ├── __init__.py
│   └── audio/
│       ├── __init__.py
│       └── separator.py       # Módulo de separación Demucs
├── config/
│   └── config.yaml            # Configuración opcional
├── test_videos/               # Videos de prueba
├── scripts/                   # Scripts auxiliares
├── tests/                     # Tests unitarios
└── .venv311/                  # Entorno virtual (no en git)
```

## 🤝 Contribuir

1. Fork el proyecto
2. Crea tu feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add AmazingFeature'`)
4. Push al branch (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## 📄 Licencia

Distribuido bajo la Licencia MIT. Ver `LICENSE` para más información.

## 🙏 Agradecimientos

- [PyAnnote](https://github.com/pyannote/pyannote-audio) - Speaker Diarization
- [MLX Whisper](https://github.com/ml-explore/mlx-examples) - Transcripción
- [Coqui TTS](https://github.com/coqui-ai/TTS) - Clonación de voz
- [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) - Sincronización labial
- [NLLB](https://github.com/facebookresearch/fairseq/tree/nllb) - Traducción

---

⭐ Si este proyecto te es útil, considera darle una estrella en GitHub!
