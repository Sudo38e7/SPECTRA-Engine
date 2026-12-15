# SPECTRA-Engine

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.75%2B-orange.svg)](https://www.rust-lang.org/)

SPECTRA-Engine — нативный Rust/CUDA движок для подготовки данных, обучения, дообучения и инференса языковых моделей.

> Проект находится в активной разработке. Поддержка функций и пресетов зависит от оборудования и должна проверяться в каждом сценарии.

## Возможности

- CLI для обучения BPE-токенизатора, подготовки датасетов, обучения, генерации и интерактивного чата.
- Rust/Candle реализация модели и нативная CUDA-сборка.
- Пакетные загрузчики с memory-mapped файлами.
- Adaptive memory и offload-модули для распределения весов и состояний оптимизатора.
- LoRA/SPECTRA-оптимизатор и инструменты квантизации/деквантизации.
- Конфигурационные пресеты для моделей от 100M до 100B параметров.

## Требования

- Windows 10/11 или Linux x86_64.
- Rust 1.75+.
- Для CUDA-сборки: NVIDIA GPU, совместимый драйвер и CUDA Toolkit.

## Сборка

```bash
git clone https://github.com/Sudo38e7/SPECTRA-Engine.git
cd SPECTRA-Engine
cargo build --release --features cuda --bin spectra
```

Проверка сборки без GPU-фич:

```bash
cargo build --release --bin spectra
```

## Быстрый старт

### Обучение токенизатора

```bash
./target/release/spectra tokenizer \
  --text-file corpus.txt \
  --vocab-size 32768 \
  --out tokenizer.json
```

### Подготовка датасета

```bash
./target/release/spectra prepare \
  --text-file corpus.txt \
  --tokenizer tokenizer.json \
  --out dataset.bin
```

### Инициализация модели

Доступные пресеты: `100m`, `1b`, `3b`, `5b`, `7b`, `10b`, `15b`, `30b`, `70b`, `100b`.

```bash
./target/release/spectra init \
  --preset 10b \
  --tokenizer tokenizer.json \
  --out model_10b.safetensors \
  --config config_10b.json
```

### Обучение

```bash
./target/release/spectra train \
  --device cuda \
  --tokenizer tokenizer.json \
  --weights model_10b.safetensors \
  --config config_10b.json \
  --text-file dataset.bin \
  --steps 2000 \
  --lr 0.0002 \
  --save-every 50 \
  --verbose
```

### Генерация и чат

```bash
./target/release/spectra generate \
  --device cuda \
  --tokenizer tokenizer.json \
  --weights model_10b.safetensors \
  --config config_10b.json \
  --prompt "Объясни принцип работы трансформера:" \
  --tokens 120 \
  --temp 0.7

./target/release/spectra chat \
  --device cuda \
  --tokenizer tokenizer.json \
  --weights model_10b.safetensors \
  --config config_10b.json
```

## Проверка

```bash
cargo fmt --all -- --check
cargo check --all-targets
cargo test --all-targets
```

Для CUDA-конфигурации дополнительно:

```bash
cargo check --all-targets --features cuda
```

## Структура

- `src/main.rs` — CLI и сценарии запуска.
- `src/model.rs` — архитектура модели.
- `src/optimizer.rs` — оптимизаторы и состояния обучения.
- `src/data.rs`, `src/datum.rs` — загрузка данных и датасеты.
- `src/memory.rs`, `src/atlas.rs` — управление памятью и весами.
- `src/tokenizer.rs`, `src/tok/` — токенизация и квантизация.
- `src/zenith/` — orchestration и мониторинг обучения.

## Участие

Ошибки и предложения принимаются через GitHub Issues. Перед pull request запустите проверки из раздела выше, опишите изменение и укажите связанные issue. Не добавляйте в репозиторий модели, датасеты, артефакты и секреты.

## Безопасность

Не публикуйте сведения об уязвимостях в публичных issues. Отправьте их через **Security → Advisories → Report a vulnerability** в GitHub, указав затронутую версию, шаги воспроизведения и предполагаемое влияние.

## Лицензия

Проект распространяется по лицензии [MIT](LICENSE).
