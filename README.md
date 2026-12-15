# SPECTRA-Engine

Нативный движок на **Rust** и **CUDA** для обучения и инференса больших языковых моделей (**1B – 100B параметров**) на одной видеокарте с **8 ГБ VRAM**.

## Ключевые технологии
- **ATLAS v2 (`src/atlas.rs`)** — автоматическое определение GPU (`nvidia-smi`), тензорных ядер (`BF16` / `FP16` / `FP4`), версии PCIe и выбор оптимальной архитектуры компиляции NVRTC.
- **DATUM (`src/datum.rs`)** — математический планировщик бюджета памяти, потолка скорости (`ceiling tok/s`) и анализа узких мест (`I/O` vs `compute`).
- **AdaptiveMemory (`src/memory.rs`)** — трёхуровневое управление памятью (`FullGpu` / `RamOffload` / `NvmeStream`) с автоматической подстройкой батча под доступную видеопамять.
- **TokDequant + INT4 (`src/tok/`)** — нативное CUDA-ядро распаковки 4-битных слоёв (`INT4 -> BF16`) на лету (сжатие дискового объёма модели в **3.6 раза**).
- **Double-Buffer Async Prefetch + LoraLinear (`src/main.rs`, `src/model.rs`)** — асинхронная предзагрузка слоёв в фоновом потоке и прямое вычисление низкоранговых адаптеров без материализации плотных матриц градиентов.

## Реальные бенчмарки (NVIDIA RTX 5060 Ti 8 ГБ VRAM + 16 ГБ DDR5)

| Модель | Параметры | Вес на диске (`BF16` -> `INT4`) | Режим | Старт | После оптимизаций |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1B** | `1.06B` | `1.97 ГБ` | `RamOffload` | `84.3 tok/s` | **`169.5 tok/s`** |
| **3B** | `3.02B` | `5.62 ГБ` -> `~1.6 ГБ` | `NvmeStream` | OOM | **`269.5 tok/s`** |
| **10B** | `9.77B` | `18.20 ГБ` -> **`5.07 ГБ`** | `NvmeStream INT4` | `30.5 tok/s` | **`169.0 tok/s`** |
| **30B** | `29.13B` | `54.26 ГБ` -> **`15.19 ГБ`** | `NvmeStream INT4` | `0.59 tok/s` | **`14.5 tok/s`** |
| **100B** | `96.95B` | `180.59 ГБ` -> **`50.69 ГБ`** | `NvmeStream INT4` | `0.07 tok/s` | **`0.87 tok/s`** (HDD) |

## Быстрый старт
```bash
# Сборка с поддержкой CUDA
cargo build --release --features cuda --bin spectra

# Инициализация модели 10B (в сжатом INT4)
./target/release/spectra init --preset 10b --tokenizer tokenizer.json --out spectra_10b.safetensors --config config_10b.json

# Обучение на бинарном mmap-датасете
./target/release/spectra train --device cuda --tokenizer tokenizer.json --weights spectra_10b.safetensors --config config_10b.json --text-file dataset.bin --steps 2000
```