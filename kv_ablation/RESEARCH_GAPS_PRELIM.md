# Focused review: fixed-budget online KV для lower-VRAM inference

**Версия:** 0.6 · **Срез источников:** 18 Dec 2026 · focused review, не систематический обзор.  
**Статус:** пользователь утвердил **фиксированную физическую KV capacity `B`, выделяемую до первого prompt token** и сохраняемую неизменной на всём prefill и decode; eviction начинается при обработке prompt. Hard budget включает K/V текущего token; transient `B+1` запрещён. Цель — для каждой policy найти минимальный проверенный `B*_m`, который non-inferior к full-cache reference; меньший `B*` означает меньший KV/VRAM budget, не более высокое качество. Выбран тип вклада — **системное исследование с известными policy baselines**, не новая eviction policy. Внесён первый end-to-end implementation pass: logical `n_ctx` отделён от `n_ctx_kv`, runner получил online fixed-B режим, а study harness — capacity gates и `B*` reports. Проверен CPU Release build; CTest policy и pure-analysis self-tests прошли. Inference, real-model fixed-B smoke, CUDA/GPU proof и `B*` model-backed integration test пока не запускались. `δ`, paired metric, decision/confidence procedure, `B` grid, workload/shortlist и target/baseline freeze остаются открытыми; основные кампании не запускались.

## 1. Выбранная линия и то, что не считается её реализацией

| Путь | Что он реально делает | Статус относительно выбранной цели |
|---|---|---|
| `kv_ablation/main.cpp` | Сохраняет прежний `postfill_ablation` путь и добавляет `fixed_budget_online`: однотокенный prefill/decode, online eviction до записи, full-cache reference, policy baselines и branch-level reports. | Код реализован, но fixed-B inference/slot reuse/attention semantics пока не проверены real-model/GPU smoke; прежние fraction TOML остаются legacy-пилотами. |
| `contextlab_cpp` | Suffix-only multi-turn prefill; trim вызывается после assistant turn, затем делаются remap/RoPE update/state serialize/restore. | Это прежняя turn-boundary линия; не является выбранным RQ. `allocated_memory_release_claim=false` в runtime. |
| Native `src/llama-kv-cache.cpp` | Cell metadata, fixed-capacity K/V tensors, удаление позиций и experimental in-place compaction; allocation остаётся размером tensor. | `n_ctx_kv` теперь передаёт отдельную физическую ёмкость в ordinary dense cache; новый audit API сообщает capacity cells и actual KV buffer bytes. Правильность reuse и lower-VRAM effect ещё требуют runtime proof. |

Прежний turn-boundary query-hidden RQ из v0.3 **снят с рекомендации**. Его benchmark-пайплайн и результаты не переносить автоматически на fixed-budget prefill+decode system study.

## 2. Source audit: где именно сейчас остаётся выделенная память

Проверенные участки локального checkout:

- `src/llama-model.cpp:19644–19745`: обычный `llama_kv_cache` создаётся с `kv_size`, который для unified cache зависит от `cparams.n_ctx`; при нескольких streams ёмкость делится на `n_seq_max`. Hybrid/recurrent/SWA идут отдельными путями. Начальный scope нужно ограничить обычным, dense, single-stream CUDA cache; нельзя автоматически обобщать вывод на все архитектуры llama.cpp.
- **Критическое coupling и внесённая separation:** `llama-context.cpp` всё ещё задаёт `cparams.n_ctx` из `params.n_ctx` (или training context), ограничивает causal `n_batch` значением `n_ctx`, а RoPE factor selection остаётся привязанным к логическому `n_ctx`. Теперь `llama_context_params.n_ctx_kv` передаётся в `cparams.n_ctx_kv`; `llama-model.cpp:create_memory()` использует его для ordinary dense KV tensor allocation, не уменьшая `n_ctx`. Это разделяет логическую позицию и число физических слотов на уровне construction. Остались требования проверить с реальным model, что все decode positions за B проходят, attention после slot reuse корректен, и никакая architecture/SWA path не получает некорректный смысл; custom smaller capacity пока запрещена для hybrid/recurrent/SWA.
- `src/llama-kv-cache.cpp:73–183`: `v_cells` и K/V tensors создаются на `kv_size`; tensor shape включает всю ёмкость. Затем tensors группируются по backend buffer type и выделяются через `ggml_backend_alloc_ctx_tensors_from_buft`.
- `ggml/src/ggml-alloc.c:1142–1192`: allocator размещает tensors в одном или нескольких backend buffers; при нескольких buffers возвращается multi-buffer wrapper. Размеры привязаны к целым tensor allocations, а не к занятым KV cells.
- `llama_memory_seq_rm` меняет occupied-cell metadata. `get_n_kv()`/`get_k()`/`get_v()` ограничивают логический view для attention, но не меняют `ne`, не уменьшают `bufs` и не освобождают GPU allocation. `memory_breakdown()` (`llama-kv-cache.cpp:473–478`) суммирует размеры backend buffers.
- `llama_kv_cache::compact()` (`llama-kv-cache.cpp:2423–2499`) переставляет survivors в начало тех же cells. `move_cell()` (`2502–2573`) копирует KV внутри существующих tensors; capacity и backing buffers остаются прежними. В текущем экспериментальном коде перенос идёт через `ggml_backend_tensor_get/set`; CUDA backend синхронизирует эти операции, а transposed V path делает мелкие копии по элементам. Это не allocator resize и не подходит как доказательство/per-token fast compaction.
- Для обычного CUDA backend `ggml_backend_cuda_buffer_type_alloc_buffer` вызывает `cudaMalloc` (`ggml-cuda.cu:693–707`), а уничтожение buffer вызывает `cudaFree` (`572–580`). Значит, физическое освобождение возможно при освобождении/пересоздании backing buffers, но не от `seq_rm()` или перемещения cells внутри них. `GGML_CUDA_ENABLE_UNIFIED_MEMORY` меняет тип выделения на managed memory; для endpoint «dedicated VRAM» его нужно явно исключить.
- Наличие `ggml_cuda_pool_vmm` не решает задачу напрямую: его `free()` только уменьшает bump/stack offset, а VMM mappings освобождаются при уничтожении всего pool (`ggml-cuda.cu:413–515`). Это внутренний scratch allocator, не динамический KV decommit API.
- `llama_context::memory_update()` (`llama-context.cpp:485–530`) сбрасывает предыдущий graph result и резервирует worst-case graph заново после update. При fixed-`B` cache, созданном до prefill, не планируется runtime swap/resize memory object; вместо этого нужно проверить, что graph/scheduler/workspace не резервируют KV или scratch пропорционально полной логической длине prompt. `n_ubatch` должен быть фиксированным и достаточно малым, чтобы peak prefill не рос вместе с длиной всего входа.
- Decode path: `llama_context::decode()` вызывает `memory->init_batch()` (`llama-context.cpp:1021+`), затем `process_ubatch()` вызывает `mctx->apply()` до graph build/compute (`738+`); graph writes K/V before attention. В runner feasibility mode каждый prompt/decode token идёт отдельным `llama_decode` (`n_ubatch=1`); перед вызовом, который заполняет уже полный B cache, runner удаляет выбранную retained position через `llama_memory_seq_rm`. Таким образом кодовый порядок не просит transient B+1. Runtime info API сверяет запрошенный B с выделенными cache cells, а runner сообщает `peak_live_kv_entries`; функциональная проверка реального slot reuse и позиционных/attention semantics ещё не запускалась. Chunked prefill остаётся отдельной оптимизацией.
- `state_write/state_read` path для host-staged `C → B` был просмотрен в предыдущем проходе и source-level выглядел size-flexible. Этот путь **снят с основного дизайна**: он сначала создаёт full-`C` prefill и поэтому не решает lower-VRAM peak-from-start. К нему можно вернуться только как к отдельному debugging/migration control; cross-capacity restore и graph/memory-object swap всё ещё не проверены запуском.

**Вывод:** occupied cells, dense compaction, число `n_kv` в view и байты, удерживаемые backend buffers, — четыре разных величины. Нынешний trim/`compact()` может менять первые три, но не четвёртую.

## 3. Candidate RQ и определения, которые нужно зафиксировать

### Предварительная формулировка

> Для обычного single-stream CUDA модели в llama.cpp может ли система с физической KV capacity `B`, выделенной **до первого prompt token**, обрабатывать prompt и subsequent decode с `live_KV ≤ B` на каждом шаге, снижать end-to-end peak VRAM настолько, чтобы фиксированный workload помещался в заранее заданный target VRAM, и сохранять качество non-inferior к full-cache reference в пределах заранее заданного `δ`? Каковы `B*`, prefill/decode cost и trade-off известных eviction policies при этом контракте?

**Цель — не улучшить качество.** Сравнения с eviction baselines нужны для контекста и честного performance/quality trade-off, но основной quality claim — сохранение качества относительно full cache, не superiority. Для метрики, где больше = лучше, пусть `Δ = Q_B − Q_full`; non-inferiority успех — нижняя граница paired CI выше `−δ`, где допустимый margin `δ` заранее обоснован и зафиксирован. Если «сохранение» должно означать симметричную эквивалентность, нужен equivalence test `|Δ| < δ`. Без выбранной task metric и `δ` качество нельзя объявлять сохранённым.

**Предварительные гипотезы системного исследования:**

- `H_mem`: создание CUDA KV cache ёмкости `B` до prefill удерживает KV backing bytes на этой фиксированной ёмкости на всём запуске; end-to-end peak `M_peak(B)` ниже full-cache `M_peak(C)`. Для целевого workload ожидаем проверить `M_peak(B) ≤ M_target < M_peak(C)` — иначе получится только memory-savings claim, не подтверждение запуска на GPU меньшего класса.
- `H_quality`: для хотя бы части известных eviction policies существует `B*`, при котором task quality non-inferior к full-cache reference по заранее выбранной paired metric/margin `δ`. Цель — **неухудшение при меньшем VRAM budget**, не улучшение качества.

Это кандидатные гипотезы. Target VRAM, workload, quality metric, `δ` и точные baselines ещё нужно согласовать. Принятый contract: `B` allocation существует до первого prompt token; budget действует на всём prefill и decode, включая K/V текущего token. Если cache заполнен, victim/slot должны быть определены до K/V write; transient `B+1` не допускается. Решение о victim может опираться только на сигналы, реально доступные к моменту eviction; для каждого baseline timing/semantics нужно либо сохранить faithful, либо явно назвать адаптацию method variant.

Для первой версии scope — одна конкретная CUDA-конфигурация, один поддерживаемый non-hybrid model, один stream, фиксированные weights/tokenizer/KV dtype и `n_ubatch=1` как на prefill, так и на decode. Пользователь выбрал **system study с опубликованными policies**, а не разработку новой eviction rule. Возможный вклад — end-to-end bounded prefill+decode и измеренное снижение target VRAM requirement в данном runtime; это кандидат на systems contribution, а не заранее заявленная novelty. Не заявлять «первый online eviction» или «первый физический reclaim».

### Почему «VRAM падает на каждом token» не является корректной целью само по себе

При fixed-capacity design cache ёмкости `B` создаётся один раз до prefill и остаётся такого же размера до завершения контекста. По мере обработки prompt число occupied entries растёт до `B`, после чего каждый шаг заменяет victim; **CUDA KV allocation не растёт вместе с total processed tokens и не должна менять размер**. На всей трассе следует различать:

1. **Logical live-KV count:** retained positions, видимые attention; hard cap `B` действует от первого prompt token до последнего decode token.
2. **KV backing bytes:** фиксированные реальные CUDA allocation, соответствующие `B`, созданные до prefill; не путать с количеством occupied cells.
3. **Total process/device VRAM:** weights, KV, graph, scratch/workspace и прочие allocations; подтверждать, что нет скрытого full-`C` cache или sequence-length-proportional buffer.
4. **End-to-end peak VRAM:** измерять от загрузки модели/создания cache через prefill и decode; это основной системный endpoint, а не snapshot после постфактум contraction.

Первичная системная цель — **запустить полный workload с `B`-sized CUDA KV allocation, созданной до prefill, на GPU/VRAM budget, где full-cache reference не помещается**, при выполнении non-inferiority quality criterion. Если эксперимент покажет только меньшее число KV bytes на той же GPU, но не пересечение реального/контролируемого memory limit, claim ограничить measured memory savings.

Prompt length и абсолютные model positions могут превышать `B`, но attention видит только выбранные retained positions. Поэтому физическая cache capacity должна быть отделена от максимальной логической позиции/context length; нельзя решать задачу простым уменьшением `n_ctx`, если оно одновременно ограничивает RoPE/позиции или длину входа. Для v0 подать prompt токен за токеном; позже проверить bounded chunked prefill с eviction до записи всего chunk.

Strict budget contract действует **и на prefill, и на decode**: новый K/V занимает освободившийся slot до того, как число retained entries могло бы превысить `B`. Source order показывает, что текущий graph копирует K/V в cache до attention; v0 может использовать eviction decision, доступное перед `apply_ubatch`, без необратимой mutation в dry-run `prepare()`. Для исследования сравниваем известные policies при их корректном timing; если baseline требует current-query score после начала forward, нужно либо интегрировать этот score до cache write, либо маркировать реализованное pre-write правило как method variant. При любом slot reuse сохранять исходные `llama_pos`: физическую позицию нельзя подменять на renumbered context index без проверки positional semantics.

## 4. Возможные allocator-механизмы

| Механизм | Что реально измеряется | Основные условия/риски | Оценка |
|---|---|---|---|
| **A. Fixed `B` capacity до prefill (primary)** | KV CUDA allocation соответствует `B` с самого начала и не зависит от total prompt/decode tokens; основная метрика — end-to-end peak VRAM и fit целевого workload. | Нужно отделить физические slots от максимальных logical positions; ограничить prefill ubatch/workspace; проверять на полном prompt+decode, что нигде не создаётся `C`-sized cache. | **Выбранная системная линия.** Не требует runtime `cudaFree` старого `C`; уменьшает peak requirement за счёт меньшей allocation изначально. |
| **B. Oversized `C` allocation + logical eviction до `B` (negative control)** | Retained cells не превышают `B`, но backing allocation остаётся `C`; изолирует эффект policy/live count от физической capacity. | Использовать ту же eviction schedule и inputs, что у fixed-`B` treatment; этот вариант заведомо не является lower-VRAM решением. | Обязательный negative system control; показывает, почему одного logical trim недостаточно. |
| **C. Paged / independently backed KV** | Возможна гибкая page allocation/decommit вместо одного contiguous B-sized tensor. | Существенный backend/kernel refactor; pool free-list не равен VRAM release; page granularity должна войти в physical budget. | Не требуется для v0, если fixed contiguous allocation `B` можно создать до prefill; оставить как future alternative. |
| **D. Post-prefill shrink `C → B`** | Освобождает часть allocation после полного prefill, но не уменьшает стартовый/prefill peak. | Не позволяет workload, не помещающийся в `C`, стартовать на меньшей GPU; adds state migration и graph lifecycle. | Снят с primary scope; только отдельный allocator experiment при самостоятельной мотивации. |

В публичной upstream discussion llama.cpp описан prototype paged cache: block manager, `llama_memory_i` implementation и отдельный ggml paged-attention op. Это полезный архитектурный контекст, но discussion/prototype нельзя считать частью данного checkout, faithful online-eviction baseline или доказательством VRAM release: нужно отдельно проверить upstream merge/status и то, возвращаются ли pages device allocator’у или только fixed pool’у. [llama.cpp discussion #21961](https://github.com/ggml-org/llama.cpp/discussions/21961)

## 5. Baseline, benchmark и measurement plan — предложения, не утверждённые настройки

### Policy baselines для system study

Разделяем **retention policy** и **физическую capacity**, чтобы сравнить известные правила при одном hard budget и отдельно доказать снижение VRAM:

- **Full-cache anchor `C`:** качество reference и memory-fit baseline; запускается на достаточно вместительной GPU.
- **Negative system control:** тот же online policy и `live_KV ≤ B`, но cache backing ёмкости `C`. Он покажет, что logical eviction сама по себе не уменьшает VRAM.
- **Fixed-`B` treatment:** cache ёмкости `B` выделен до первого prompt token. При одинаковом policy/inputs качество должно соответствовать negative control, а KV allocation быть меньше.
- **Known policies at matched physical budget:** random с фиксированными seeds, recent/sliding window, sink+recent (StreamingLLM-like), затем компактный shortlist online методов — например H₂O/Scissorhands и один современный online comparator вроде InertiaKV или Nexus Sampling. Включать только после сверки их phase, scoring signal, refresh schedule, per-head budget и decision timing.

Все методы должны действовать с первого prompt token и продолжаться в decode. Если опубликованный метод начинается после prefill, требует future/current-query signal, либо его original cache budget/timing невозможно сохранить при strict pre-write B, честно обозначить адаптацию как method variant, а не faithful reproduction. Не нужно портировать весь список из обзора: сначала выбрать 2–4 сопоставимых policies. Сравнение ведётся по минимальному `B*`, при котором метод достигает заранее заданной non-inferiority к full-cache, а не по цели «улучшить качество».

### Benchmark-кандидат

Нужны prompt’ы длиннее `B`, чтобы eviction происходил уже в prefill, плюс достаточно длинный output, чтобы повторные overflow events случались и в decode. Сравнивать одни и те же tokenized prompts/output lengths, task cases и seeds; проверить retrieval spans в разных позициях/дистанциях и длинный контекст. LongBench может дать базовый набор, но benchmark/split нужно выбрать до кампании; authored lexical cases оставить только как smoke.

Для каждого policy построить quality-versus-`B` curve и определить `B*` по paired non-inferiority margin `δ` относительно full-cache. Primary claim — один и тот же фиксированный workload помещается в меньший VRAM budget при non-inferior качестве. Дополнительно показать prefill throughput, decode tokens/s, inter-token latency и scorer overhead: меньший memory footprint не должен скрывать стоимость последовательного prefill или scoring.

### End-to-end VRAM validation

1. Запустить на **изолированном GPU**, `GGML_CUDA_ENABLE_UNIFIED_MEMORY` unset; зафиксировать модель, weights/KV dtype, backend, batch/ubatch и доступную VRAM. Синхронизировать CUDA перед snapshots.
2. Логировать (a) размеры и lifetime KV backend buffers; (b) `cudaMemGetInfo`; (c) process-level NVML memory. Основное измерение — peak от model load/cache construction через конец decode; внутренний allocator log нужен, чтобы проверить, что allocation действительно `B`-sized и никакой скрытый full-`C` buffer не выделен.
3. Раздельно записывать model/weights, KV, graph/workspace и total process peak; фазовые peaks: model load, cache construction, prompt prefill, decode. Зафиксировать prompt length, output length, `n_ubatch` и scorer overhead. Проверять, что compute/workspace memory не растёт линейно со всей длиной prompt при bounded ubatch.
4. Для прямого hardware claim определить `M_target` как реально доступную VRAM после прочих процессов/reservations и провести fit test на target GPU либо под воспроизводимым memory cap: full cache не помещается, fixed-`B` workload запускается полностью. Без такого пересечения claim ограничить снижением measured peak, не «работой на меньшей GPU».
5. Acceptance gate до quality campaign: cache ёмкости `B` создаётся до prefill и не меняется; prompt длины `L>B` и decode корректно проходят при сохранении исходных positions; `live_count ≤ B` при каждом prefill/decode write, без transient `B+1`; logits/generation совпадают с full-cache при отключённой eviction и нет stale graph/cache pointers.

### До любой основной кампании

1. Реализовать/проверить fixed-`B` cache с самого старта и eviction на prompt prefill плюс decode; разделить physical capacity и logical max positions/context length.
2. Зафиксировать один initial `B`/sweep plan, single stream, `n_ubatch=1` для feasibility, strict pre-write/write-slot budget и точный target VRAM.
3. Утвердить известные policy baselines, benchmark split, primary metric и `δ`; сравнивать методы при matched physical bytes и одинаковом workload.
4. Провести только isolated CUDA feasibility proof и correctness preflight — не основную quality campaign.
5. Запускать `campaign-4070.toml` / `experiment-4070*.toml` только после успешного acceptance gate и отдельного согласования.

## 6. Зафиксированные решения и открытые параметры

Пользователь утвердил:

1. **Fixed physical capacity:** allocate cache `B` до первого prompt token и не менять его размер на протяжении prefill/decode; eviction начинается во время обработки prompt. Для workload с total tokens > `B` сохраняется только выбранный subset; logical positions остаются исходными.
2. **Strict budget:** `B` включает K/V текущего token на всех фазах; victim/slot management не допускает transient `B+1`. Feasibility v0 — single stream и `n_ubatch=1` на prompt и decode; далее возможен bounded chunked prefill.
3. **Цель и primary outcome:** для каждой policy `m` найти `B*_m = min{B: quality_m(B) non-inferior к full-cache в заранее заданном допуске δ}`; затем сравнить VRAM/peak при этих минимальных бюджетах. Это поиск минимальной памяти при quality floor, не «лучшего качества». Если ни один проверенный `B` не проходит gate, так и сообщить; не экстраполировать.
4. **Тип вклада:** system study с известными eviction policies; новую policy не заявляем. Системный claim должен опираться на end-to-end peak и fit на реальном/контролируемом target VRAM, а не только на число occupied cells. Точная paired metric, `δ`, confidence procedure, `B` sweep и target VRAM пока открыты.

Открыты: exact `B`/budget sweep, target memory tier, модель/benchmark/workload, metric/`δ`, policy shortlist и decision/confidence procedure. Harness требует указать `method_id` и общий B-grid, и поддерживает paired-example one-sided bootstrap с optional Bonferroni adjustment; это кандидатная реализация, не утверждённый протокол. Runtime implementation compiled в CPU Release, policy unit tests прошли; новый real-model fixed-B integration script добавлен, но не запускался из-за отсутствия локальной GGUF fixture. Необходимо isolated GPU proof: точное `B` allocation, отсутствие transient B+1, monotonic logical positions при cell reuse, RoPE/attention correctness и branch-level VRAM/fitting на target. Пост-prefill `C → B` migration, state serialization и runtime memory-object swap сняты с primary path; основные quality/performance кампании не запускались.
