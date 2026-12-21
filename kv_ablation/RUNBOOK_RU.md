# Fixed-B v1: точные шаги до полного запуска

Этот runbook заменяет прежние инструкции для Llama 1B smoke и fraction-пилотов. **Не запускайте старый** `experiment-fixedB-gpu-smoke.toml`: он относится к Llama 1B и не проверяет primary Qwen3-4B. Исходники в текущем дереве не сбрасывать; `git status` уже содержит более ранние незакоммиченные изменения/удаления.

> **Текущий hard stop:** официальный PG-19 split/mirror и pinned model SHA подтверждены; владелец одобрил variable-length fallback, а подготовленный набор прошёл проверку: 376 окон и ровно 100 независимых book clusters. Короткие книги отмечены в schema-v2 manifest с фактическими длинами и caps. Qwen3-4B CUDA smoke и C=65,536 full-cache runtime preflight на целевой RTX 4070 ещё не выполнены (в этой sandbox нет CUDA/`nvidia-smi`). До успешного smoke и preflight primary не запускать.

Для автоматического цикла на target-host добавлен корневой `./run.sh`: `./run.sh help` показывает этапы, `./run.sh all` выполняет pinned PG-19 preparation → CUDA build/CTest → Qwen3-4B smoke → C=65,536 primary preflight → возобновляемый полный запуск и проверку `COMPLETE.json`. Корректные локальные hashes модели/данных переиспользуются; старые WikiText/SST-2 archives — legacy pilots и primary не нужны. Не запускайте `all` до готовности целевого GPU.

## Зафиксированный primary

- RTX 4070 Laptop, заявленный класс 8 GiB; доступен i9-хост. Последний присланный `free -h`: 14 GiB RAM всего, около 10 GiB available, swap отсутствует.
- Qwen3-4B-Instruct-2507 Q4_K_M, закреплённый SHA в TOML.
- PG-19 test: книги обрабатываются именно tokenizer’ом этого GGUF. `C=65,536` — верхняя граница контекста. Для длинных книг без изменений используются окна prompt 49,152 + teacher-forced continuation 16,384, stride 16,384; неполный хвост не оценивается, target-части внутри книги не перекрываются. Для книги с `n < 65,536` source tokens используется одно fallback-окно: `target=min(16,384,n−1)`, `prompt=n−target`; фактические prompt/target/context lengths записаны в каждом JSONL record и schema-v2 manifest. В текущем Qwen3 GGUF автоматические BOS/EOS для prompt выключены, поэтому фактическая prompt length совпадает с этой формулой. B-grid, методы, модель, датасет и статистический план не меняются.
- `B = 1,024; 2,048; 4,096; 8,192; 16,384; 32,768`; policies — `sliding_window` и StreamingLLM-style с четырьмя sink-токенами. H₂O не входит в primary.
- Метрика `mean_nll`, одинаковые target token IDs для full-cache и treatment. Bootstrap ресэмплирует **книги целиком**, сохраняя все окна выбранной книги вместе; 100,000 повторов. 95% family-wise Bonferroni по 12 policy×B gates даёт per-gate confidence 99.5833%.
- Зафиксированный margin: `δ_NLL = ln(1.05) = 0.04879016416943205` nats/token, что эквивалентно допуску не более +5% относительного PPL (`PPL_B/PPL_full ≤ 1.05`). Универсального опубликованного δ для fixed-B NLL на Qwen3-4B/PG-19 нет. Аналог для масштаба: независимый открытый запуск Qwen3-0.6B на PG-19 с 1,024-token/4-sink cache сообщает +6.3% PPL (95% CI +4.7…+8.2%) на tokens 1,024–40,960; это одна модель/книга и не peer-reviewed, поэтому не переносим результат как прогноз и не выдаём за основание стандарта. Выбираем 5% как заранее интерпретируемый, намеренно немного более строгий operational порог, который отсекает подобный point estimate. Оригинальная StreamingLLM также показывает, что four-sink cache радикально лучше window-only на первом PG-19 book (PPL 5.40 против 5,158.07), но это не сравнение с full-cache и не обоснование численного δ. Источники: [StreamingLLM, ICLR 2024](https://arxiv.org/abs/2309.17453); [Qwen3/PG-19 sink-cache reproduction](https://github.com/buttaRahul/Attention_sinks). Маржинальные решения остаются задачеспецифичными.

### Почему в primary задан `gpu_layers = 16`

Для Qwen3-4B F16 KV ориентировочно 144 KiB/token, то есть около 9 GiB при C=65,536. При 36 слоях 16 GPU-слоёв соответствуют примерно 4 GiB KV на GPU и 20 CPU-слоям — около 5 GiB KV в host RAM. Веса, work buffers, allocator и display memory добавляются отдельно. Это стартовая CPU/GPU split-настройка под известные 8-GiB GPU и около 10 GiB available RAM; это **оценка, не доказательство fit**. `kv-study --preflight` фактически загружает модель, проверяет все tokenized inputs/условия и создаёт один full-cache context при C=65,536; он **не** выделяет каждый из 12 меньших B-context. Фактические B allocations/evictions проверяются на smoke и в каждом primary treatment checkpoint. Если full-cache preflight не проходит, серию не запускайте.

## 1. CUDA-сборка

Команды ниже выполнять из корня `/path/to/llama-dynamic-context`. Сначала убедитесь, что `build-cuda` относится к этому дереву, и проверьте устройство:

```bash
cd /path/to/llama-dynamic-context
printf '%s\n' '--- build source and CUDA flag ---'
grep -E '^(CMAKE_HOME_DIRECTORY|GGML_CUDA|KV_ABLATION_TEST_MODEL):' build-cuda/CMakeCache.txt
printf '%s\n' '--- GPU ---'
nvidia-smi
```

Если `CMAKE_HOME_DIRECTORY` указывает не на текущий проект, не переиспользуйте этот каталог. Затем пересоберите CUDA binary и PG-19 tokenizer-preparer; model-backed CTest здесь специально не включён:

```bash
cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DKV_ABLATION_TEST_MODEL:FILEPATH=
cmake --build build-cuda --target kv-ablation kv-study kv-pg19-prepare kv-ablation-tests kv-campaign -j2
ctest --test-dir build-cuda -R 'kv-ablation-policy|kv-study-analysis' --output-on-failure
```

Требуется успешный Release build, оба CTest должны пройти. `kv-study-analysis` содержит regression check, что cluster-bootstrap повторно берёт **все окна книги**, а не отдельные окна.

## 2. Qwen3-4B GPU correctness smoke

Smoke-конфиг — `kv_ablation/experiment-fixedB-qwen3-4b-gpu-smoke.toml`, данные — `kv_ablation/datasets/demo-qwen3-4b-fixedb-smoke.jsonl`. Он запускает ту же Qwen3-4B, что и primary, на коротком `C=8,192`: B=1,024 должен реально делать prefill/decode eviction и повторно использовать слоты; B=8,192 — no-eviction контроль. Это проверяет реальный GPU decode и программные live-cell инварианты, но **не** доказывает correctness на C=65,536 и не является quality-результатом.

Сначала загрузите модель, проверьте архитектуру/контексты, но не делайте inference:

```bash
./build-cuda/bin/kv-study --preflight kv_ablation/experiment-fixedB-qwen3-4b-gpu-smoke.toml
```

При успешном preflight запустите smoke и автоматическую проверку raw checkpoints:

```bash
./build-cuda/bin/kv-study kv_ablation/experiment-fixedB-qwen3-4b-gpu-smoke.toml
python3 kv_ablation/verify_qwen3_smoke.py study-results-fixedB-qwen3-4b-gpu-smoke
```

Результаты разных бинарников/config identity намеренно остаются в отдельных подкаталогах одного output directory. Поэтому verifier принимает либо точный identity-каталог, напечатанный `kv-study` после `Results:`, либо родительский output directory и тогда проверяет самый свежий `COMPLETE.json`; наличие более старых завершённых запусков само по себе не является ошибкой. Корневой `./run.sh` передаёт verifier точный каталог текущего smoke.

Проверка должна закончиться `Qwen3-4B fixed-B CUDA smoke checks passed`. Она требует: выделенные KV cells точно равны B; peak live не превышает B; у B=1,024 есть eviction; B=8,192 не делает eviction и совпадает с full-cache в пределах `baseline_tolerance`; есть ненулевой device KV и per-request worker RSS. Если `gpu_layers=99` не проходит по VRAM, в smoke TOML замените только `gpu_layers = 99` на `gpu_layers = 16`, повторите smoke под тем же новым бинарником и сохраните это изменение. Не меняйте context/B или не называйте CPU-run GPU smoke.

## 3. Получить и подготовить PG-19 test books

Parquet shard 100 PG-19 test books закреплён на revision `b7bca68072ef1d86348f080bbda0996648d94315`; ожидаемый SHA-256 проверяется скриптом. Источник — Parquet mirror `emozilla/pg19`, содержащий канонический test split; в работе сохраните pinned revision и checksum.

```bash
mkdir -p data models
curl --fail --location --proto '=https' --proto-redir '=https' \
  --output data/pg19-test-00000-of-00001-29a571947c0b5ccc.parquet \
  'https://huggingface.co/datasets/emozilla/pg19/resolve/b7bca68072ef1d86348f080bbda0996648d94315/data/test-00000-of-00001-29a571947c0b5ccc.parquet'
echo '9aae5ddf035760257458cff08d2575d78a15f84eff867af7a87eff0681b01bfc  data/pg19-test-00000-of-00001-29a571947c0b5ccc.parquet' | sha256sum -c -
```

Извлечение требует только `pyarrow`; создайте отдельное окружение, чтобы не менять системный Python:

```bash
python3 -m venv .venv-pg19
source .venv-pg19/bin/activate
python -m pip install --upgrade pip
python -m pip install pyarrow
python kv_ablation/prepare_pg19_books.py \
  --parquet data/pg19-test-00000-of-00001-29a571947c0b5ccc.parquet \
  --out data/pg19-test-books.jsonl
```

`prepare_pg19_books.py` проверяет точный shard SHA и 100 строк, затем сохраняет одну целую книгу на JSONL-строку. Затем подтвердите принадлежность именно официальному test split и точное совпадение содержимого с первоисточником (разрешена только нормализация CRLF/CR → LF):

```bash
python kv_ablation/verify_pg19_upstream.py \
  --books data/pg19-test-books.jsonl \
  --out data/pg19-upstream-verification.json \
  --workers 8
```

Принимается только `Verified 100/100 PG-19 test books against official GCS objects.` и `status=verified` в отчёте. Активируйте ту же `.venv-pg19` для последующих Python-команд, если она нужна.

Сначала проверьте, что pinned GGUF на месте и его SHA совпадает. Если его ещё нет, успешный smoke preflight уже должен был скачать и проверить его автоматически:

```bash
MODEL="$PWD/models/qwen3-4b-instruct-2507-q4_k_m.gguf"
test -r "$MODEL" || { echo "Нет модели: $MODEL — сначала завершите smoke preflight"; exit 1; }
echo '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597  models/qwen3-4b-instruct-2507-q4_k_m.gguf' | sha256sum -c -
./build-cuda/bin/kv-pg19-prepare \
  data/pg19-test-books.jsonl "$MODEL" \
  data/pg19-qwen3-4b-c65536.jsonl \
  65536 49152 16384
```

Preparer CPU-токенизирует каждую целую книгу тем же GGUF в `vocab_only` режиме (веса не загружаются), учитывает настроенные моделью BOS/EOS внутри prompt-бюджета и записывает полноразмерные prompt/target token-ID arrays. `manifest.json` schema v2 содержит source/model/output SHA-256, выбранную length policy, числа полных/fallback окон и книг, фактические min/max prompt/target/context lengths глобально и по книге, а также непросчитанные prefix/suffix. При fallback одна книга даёт ровно одно окно, `target=min(16,384,n−1)`, `prompt_body=n−target`; это не перекрывается с другими scored regions. Длинные книги оставляют прежние окна и stride 16,384.

Подготовленный набор после одобренного fallback проверен скриптом, который сверяет JSONL SHA с manifest, явные `cluster_id`, token-ID array lengths, формулу fallback для каждой короткой книги, границы/stride длинных окон, per-book и total accounting, prompt/target/context caps, source JSONL SHA и локальный GGUF SHA:

```bash
python kv_ablation/verify_pg19_prepared.py \
  --prepared data/pg19-qwen3-4b-c65536.jsonl \
  --manifest data/pg19-qwen3-4b-c65536.jsonl.manifest.json \
  --source-books data/pg19-test-books.jsonl \
  --model "$MODEL" \
  --allow-path-relocation
```

Текущий acceptance summary: `book_count=100`, `independent_book_clusters=100`, `window_count=376` (328 full windows из 52 длинных книг + 48 fallback windows из 48 коротких книг), `books_without_windows=0`. Caps остаются `context<=65,536`, `prompt<=49,152`, `target<=16,384`; фактический диапазон prompt `1..49,152`, target `3,531..16,384`, context `3,532..65,536`. `source_tokens_total=9,974,648`, `scored_target_tokens_total=6,101,373`, unscored prefix `3,452,484`, suffix `420,791`. Текущий prepared JSONL SHA-256: `8cad2fc72eda32a9144a7e4c6ff389fe32238a2759f64050ceaa387e36780002`; manifest file SHA-256: `83f670a09afc4705fdad53b8c705785f74e51687d8027968016b888cbd3d2e7b`; raw source SHA `d9c48afd900616104337272e8070329c7c75af58078d46bad138d71d7e2d9833`; tokenizer GGUF SHA `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`. Audit outputs are `data/pg19-qwen3-prepare-fallback.log` and `data/pg19-qwen3-prepared-validation.log`. При повторной подготовке повторите проверку и обновите все hashes/документацию, если выход изменился.

`dataset.expected_clusters=100` в primary TOML блокирует `kv-study` до загрузки модели/inference, если JSONL не содержит ровно 100 явных уникальных cluster IDs. Не редактируйте подготовленный JSONL и не меняйте GGUF после подготовки.

Для согласованного short-book fallback `prompt_token_count` может быть равен 1. Это валидно для `fixed_budget_online`: prompt и scored continuation подаются в один и тот же online-поток, поэтому защищённый sink-префикс длины 4 заполняется первыми токенами continuation до первой eviction (при зафиксированном B это происходит намного позже). Preflight не должен требовать, чтобы весь protected prefix уже находился в начальном prompt. Ограничение `prompt >= 3` и `protected_prefix <= prompt - 2` остаётся только для старого `postfill_ablation` режима; fallback, набор окон и параметры primary не меняйте.

Перед inference `kv-study` сравнит `tokenizer_model_sha256` каждой записи с SHA активной модели.

## 4. Primary preflight — пока без основного inference

Проверьте остаток host RAM и GPU непосредственно перед preflight. Учитывайте предыдущий вывод i9 (10 GiB available, swap 0): закройте лишние GPU/RAM процессы. Не запускайте preflight/full study параллельно с другой кампанией.

```bash
free -h
nvidia-smi
./build-cuda/bin/kv-study --preflight kv_ablation/experiment-fixedB-primary-qwen3-4b-pg19.toml
```

Preflight скачает/проверит модель при необходимости, проверит все tokenized windows и конфигурации, затем создаст один full-cache context при C=65,536; inference и 12 fixed-B allocations он не запускает. Явный `kv-study --preflight` всегда выполняет свежую проверку и перезаписывает старый preflight report/checksum, а не принимает закешированный результат от прежнего бинарника. После успеха найдите отчёт:

```bash
find study-results-fixedB-primary-qwen3-4b-pg19 -name 'preflight-model-0.json' -o -name 'plan.json'
```

Если preflight завершился ошибкой создания context, OOM, зависанием или остановкой ядром, **не запускайте** primary. Сначала посмотрите соответствующий `preflight-model-0.json`, `preflight-model-0.log`, `nvidia-smi`, `free -h` и (если доступно) `dmesg -T | tail -100`. В primary TOML исходно стоит `gpu_layers = 16`. При конкретной CUDA OOM, когда host RAM остаётся, попробуйте `gpu_layers = 12` и повторите preflight; это переносит часть KV из GPU в RAM. При host OOM не уменьшайте GPU layers; сперва остановитесь и проверьте, свободны ли GPU и RAM. Не лечите ошибку молча уменьшением C, B-grid или batch — это уже другой протокол/manifest.

## 5. Полный primary запуск и возобновление

Запускать только после успешных CUDA smoke **и** primary preflight. Команда идёт из корня проекта, использует уникальный output directory и сохраняет консольный лог отдельно от identity-каталога:

```bash
mkdir -p study-results-fixedB-primary-qwen3-4b-pg19
set -o pipefail
./build-cuda/bin/kv-study kv_ablation/experiment-fixedB-primary-qwen3-4b-pg19.toml \
  2>&1 | tee study-results-fixedB-primary-qwen3-4b-pg19/console.log
```

Текущий harness сохраняет атомарные per-window checkpoints и отдельный общий full-cache reference **один раз на окно/кандидат**, затем использует его во всех 12 B-policy условиях. Условие `baseline_reference_reused=true` в `measurements.csv` означает повторное использование, а не повторный full-cache inference. Это уменьшает вычисления, не меняя pairing: каждый treatment всё ещё сравнивается с тем же full-cache output и target token IDs. Полный кэш хранит один экземпляр per-token NLL в `raw/model-0/full-cache-reference/`; fixed-B checkpoints хранят baseline sum/count/hash и treatment per-token NLL.

Из-за строгой online-семантики fixed-B обрабатывает prefill по одному токену с eviction до следующей записи. Число treatment jobs будет `window_count × 12`, плюс один full-cache reference на окно; при C=65,536 полный расчёт может быть длительным. Точное время появится только после фактического target-GPU run. Не запускайте второй процесс на том же output directory. Ctrl+C/SIGTERM безопасно оставляет checkpoints; для resume повторите **в точности ту же команду и тот же TOML**. Не меняйте config, модель или JSONL посреди серии.

Основной признак полного завершения — `COMPLETE.json`, не просто наличие таблиц:

```bash
find study-results-fixedB-primary-qwen3-4b-pg19 -name COMPLETE.json -print
```

В каталоге рядом с ним проверьте `plan.json`, `summary.csv`, `inference.csv`, `capacity-gates.csv`, `b-star.csv`, `measurements.csv`, `performance.csv`, `gpu-samples.csv` и `COMPLETE.json`. В `plan.json` ожидаются 12 условий, `bootstrap_unit=cluster_id`, `bootstrap_independent_units=100`, 100,000 bootstrap samples и per-test confidence около 0.9958333. В capacity gates ожидаются ровно 12 строк, `resampling_unit=cluster_id`, `decision_rule=paired_cluster_bootstrap_bonferroni_one_sided`; `B*` — только минимальный действительно проверенный B или `no_tested_capacity_passed`. Никакой интерполяции. Если dataset manifest или `plan.json` не показывает ровно 100 уникальных book clusters, результат не является принятым primary.

## 6. Память и файлы результатов

- `measurements.csv`: `worker_request_peak_rss_kib` — Linux `/proc/<worker-pid>/status:VmHWM`, сбрасываемый перед каждым request через `clear_refs=5`; это peak RSS runner worker на одну фазу/branch, а не на всё время жизни worker. `performance.csv` агрегирует максимумы; `COMPLETE.json` содержит отдельный lifetime peak процесса `kv-study`.
- `allocated_kv_bytes`, `device_allocated_kv_bytes` — точные размеры KV buffers по backend API, отдельно от полного процесса. `peak_live_kv_entries <= B` проверяется в runner перед/после каждой записи; при чтении raw treatment проверьте `allocated_kv_cells == kv_capacity_tokens`.
- `gpu-samples.csv`/`*_global_peak_mib` — sampled **global** `nvidia-smi` memory, не process-specific и не гарантия отсутствия краткого GPU-пика. Не выдавайте эти значения за process-level VRAM. Состояние других GPU процессов нужно записывать/держать под контролем.
- `capacity-gates.csv` — point estimate и скорректированная one-sided upper bound для harm; для NLL harm=`NLL_B − NLL_full`. Gate проходит, только если upper bound ≤ δ.
- `b-star.csv`: минимальный тестированный B, проходящий quality gate; иначе `no_tested_capacity_passed`.

Raw checkpoints имеют внутренний checksum. Общий full-cache reference в `raw/model-0/full-cache-reference/` имеет свой checksum/signature; не переносите его в другой output tree или к иной модели/датасету. Старые результаты после смены бинарника, TOML, GGUF или prepared JSONL не смешиваются с новым identity.

## 7. Что не считать завершённой валидацией

Qwen3-4B smoke + успешный primary preflight подтверждают запуск на выбранной модели и возможность выделить заданные contexts; они не являются независимым оракулом для RoPE/attention после eviction, не подтверждают качество PG-19 и не заменяют оценку process-specific GPU peak. До начала primary обязательны реальные smoke/preflight на целевом устройстве; до публикации отдельно потребуются independent semantic checks, аппаратная оценка и анализ ограничений PG-19/tokenizer/quantization. Старые `experiment-4070*.toml` и `campaign-4070.toml` остаются fraction/postfill-пилотами и для primary не используются.
