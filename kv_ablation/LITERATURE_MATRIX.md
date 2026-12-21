# KV-cache eviction: literature map for fixed-budget long-context inference

**Версия:** 0.6 — focused review, не систематический обзор. **Срез источников:** 18 Dec 2026.  
**Scope:** online token-level eviction при fixed physical KV capacity `B`, созданной **до первого prompt token** и сохраняемой на всём prefill + decode. Цель — найти минимальный проверенный `B*_m` на policy при non-inferior качестве относительно full cache; меньший `B*` означает меньшую память, не более высокое качество. Пользователь выбрал **system study с известными policies**, не новую eviction policy. `B` включает current K/V write, transient `B+1` запрещён. Добавлен первый CPU-buildable `n_ctx_kv`/runner/study implementation pass, но fixed-B inference и GPU proof не прошли. Exact target VRAM, baseline shortlist, benchmark/workload, δ, metric/confidence/decision procedure и B-grid остаются открытыми.

> Результаты статей ниже — выводы авторов в их setting’ах, а не напрямую сопоставимые числа. В этом обзоре отдельно различаются logical tokens, физические pages, bytes в backend buffers и VRAM, вернувшаяся device allocator’у. Перед baseline-selection сверить код, attention backend, allocation semantics и полные протоколы.

## 1. Таксономия и сопоставимые семейства

| Семейство | Методы / ориентир | Где принимается решение | Сигнал / правило | Сопоставимый вопрос |
|---|---|---|---|---|
| Позиционные eviction controls | FIFO / oldest, sliding window; StreamingLLM | Streaming с фиксированным размером cache | Оставить последние `W`; StreamingLLM дополнительно сохраняет начальные attention sinks | Какой minimum `B*` нужен, чтобы удержать non-inferiority к full cache при bounded prefill + decode, и каковы latency costs? |
| Онлайн по исторической attention | H₂O, Scissorhands, TOVA, InertiaKV | Decode, поддержание фиксированной ёмкости | Накопленная attention; persistence/history window; attention последнего query; EMA по score с периодическим refresh | Как scoring и temporal aggregation влияют на качество, overhead и decode throughput при одинаковой live ёмкости? |
| Одноразовый prefill scorer | SnapKV, PyramidKV, Ada-KV | Обычно после/в конце prefill; некоторые варианты адаптируются к chunked prefill | Наблюдательное окно; разные бюджеты по слоям/головам | Кто сохраняет полезные токены для последующей генерации при одном бюджете; сколько стоит prefill peak и scoring? |
| Query-agnostic / future utility | KeyDiff, KVzip, Expected Attention, KVP, Fast KVzip | В зависимости от метода — chunked prefill и/или decode | Геометрия key; реконструкция контекста; прогноз будущих query; обученная ranking policy/gate | Можно ли сжать один контекст для неизвестных будущих запросов и переиспользовать cache? Какова цена независимости от query? |
| Output-aware saliency / global influence | OBCache, PRKV, ContourKV | Prefill и/или online decode, зависит от метода | Ошибка выхода при pruning; propagation по attention-графу; KVzip score под физически enforced budget | Улучшает ли более дорогой utility scorer сохранность полезной информации при matched physical budget? |
| Head-level/hybrid compression | DuoAttention, PruLong | Голову/слой назначают заранее или по обученному профилю; затем смешанный/full vs windowed cache | Retrieval-vs-streaming head specialization; обучаемое распределение full-cache head’ов | Когда полезнее решать *какие головы* получают память, чем ранжировать токены в каждой голове? Это отдельный класс, не чистый token-level eviction. |

**Операционное различие:** post-fill eviction может уменьшить steady-state cache, но не позволяет стартовать на GPU, которой не хватает памяти для full prefill cache. Основной system contract здесь — physical capacity `B` существует до первого prompt token, и online policy действует как во время prefill, так и в decode. Методы, которые начинают только после prefill, не удовлетворяют этому contract без явно помеченной адаптации. Сравнение включает lifecycle peak, scorer/eviction overhead и fit target VRAM.

## 2. Основные методы и статус публикации

| Метод | Подтверждённый статус | Механика и важное ограничение для baseline |
|---|---|---|
| **H₂O** | NeurIPS 2023 | Online heavy-hitter policy: сочетает recent window с накопленной attention importance. Нужен правильный attention-state/update, а не одноразовое удаление «oldest». [Статья](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6ceefa7b15572587b78ecfcebb2827f8-Abstract-Conference.html). |
| **Scissorhands** | NeurIPS 2023 | Decode-time persistence-of-importance; использует историю attention и сохраняет recent window. Хороший ранний baseline, но нужны точные hyperparameters/history window. [Статья](https://neurips.cc/virtual/2023/poster/72050). |
| **StreamingLLM** | ICLR 2024 | Первые sink-токены плюс rolling recent window; удаляется середина. Это streaming control, а не универсальная оценка семантической важности. [Статья](https://openreview.net/forum?id=NG7sS51zVF). |
| **TOVA** | EMNLP 2024 | На decode шаге удаляет токен с минимальным attention текущего последнего query; в статье описаны варианты по head/layer. Не подменять его операцией `newest-delete`. [Статья](https://aclanthology.org/2024.emnlp-main.1043/). |
| **SnapKV** | NeurIPS 2024 | Per-head prefill selection: attention от конца prompt / observation window, затем выбор кластеризованных важных позиций. Query-aware, если вопрос входит в этот конец prompt/window. [Статья](https://neurips.cc/virtual/2024/poster/93531). |
| **PyramidKV** | COLM 2025 | Вариант SnapKV с пирамидальным распределением бюджета: обычно больше на нижних слоях, меньше на верхних; сохраняет последние instruction-токены. Слой/голова получает разный размер кеша. [Статья](https://www.microsoft.com/en-us/research/publication/pyramidkv-dynamic-kv-cache-compression-based-on-pyramidal-information-funneling/). |
| **Ada-KV** | NeurIPS 2025 | Адаптивно распределяет per-layer budget между головами; plug-in к SnapKV/PyramidKV, не отдельный scoring signal. При сравнении нужно фиксировать общий бюджет, а не только долю на каждую голову. [Статья](https://arxiv.org/abs/2407.11550). |
| **DuoAttention** | ICLR 2025 | Размечает головы как retrieval или streaming; первым оставляет полный KV, вторым — sink+window. Использует offline optimization/synthetic data. Релевантный hybrid baseline, но не «ещё одна token-scoring policy». [Статья](https://openreview.net/forum?id=cFu7ze7xUm). |
| **KeyDiff** | NeurIPS 2025 | Query-free key geometry: оставляет key-векторы, отличающиеся от среднего направления; предназначен для строгого бюджета/chunked prompt и не требует attention matrix. Особо полезный современный baseline для resource-constrained inference. [Статья](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0907335ecf28faf15be54485dbcbe70e-Abstract-Conference.html). |
| **KVzip** | NeurIPS 2025 Oral | Query-agnostic context reconstruction: оценивает KV по максимальному attention во время повторного teacher-forced воспроизведения контекста; ориентирован на переиспользуемый cache, но добавляет заметную работу prefill/scoring. [Статья](https://neurips.cc/virtual/2025/loc/mexico-city/oral/130309). |
| **PruLong / KV footprint** | arXiv preprint (2025; venue не подтверждён в этом проходе) | Метрика time-integrated KV footprint и оптимизация того, какие головы оставлять в режиме full/recent. Важный lifecycle-протокол; не следует цитировать статус как peer-reviewed без повторной проверки. [Статья](https://arxiv.org/abs/2506.17121). |
| **Expected Attention** | arXiv; submission на ICLR 2026 **отклонён** (OpenReview decision, 26 Jan 2026) | Аналитическая оценка будущей attention/query distribution. Сильный алгоритмический кандидат и часть KVPress, но submission/результаты нельзя называть peer-reviewed публикацией. Рецензии отдельно критиковали полноту эффективности и сравнения; это дополнительный мотив измерять end-to-end. [OpenReview и решение](https://openreview.net/forum?id=VmojW15eRc), [arXiv](https://arxiv.org/abs/2510.00636). |
| **KVP (KV Policy)** | ICML 2026 | Per-head RL/ranking agents обучаются на заранее собранных generation traces с будущей utility; модель inference не меняется. Сильный learned baseline, но требователен к обучающим traces и оценке generalization. [Статья](https://arxiv.org/abs/2602.10238). |
| **OBCache** | ICML 2026 | Output-perturbation / structured-pruning score для K, V или KV pair; может быть обёрнут вокруг разных scheduler’ов (H₂O/TOVA/SnapKV/AdaKV), то есть сравнивать нужно фиксируя scheduler. [Статья](https://arxiv.org/abs/2510.07651). |
| **Fast KVzip** | NeurIPS 2026 | Лёгкие обучаемые gates дистиллируют KVzip/reconstruction importance; применяется на chunked prefill и decode. Новый сильный baseline, но требует gate training/checkpoint для target model. [Статья](https://arxiv.org/abs/2601.17668). |
| **InertiaKV / InertiaKV-Lazy** | EMNLP 2026 | Decode-time EMA temporal aggregation; lazy-refresh снижает частоту scoring. Эта линия прямо делает temporal update / refresh отдельной переменной исследования, а не только scoring rule. [Статья](https://arxiv.org/abs/2609.03515). |
| **PRKV** | NeurIPS 2026 | Personalized PageRank по attention-induced графу для propagation глобальной важности; рассматривает prefill/decode. Новый method baseline, но сложнее и потенциально дороже простых правил. [Статья](https://arxiv.org/abs/2611.24969). |
| **ContourKV** | NeurIPS 2026 workshop | Использует KVzip score, но принудительно обеспечивает одинаковый физический per-head budget и реально удаляет cache entries. Важен как доказательство, что «выбрано по маске» не всегда значит «освободилась память». [Статья](https://arxiv.org/abs/2608.25230). |

### 2.1. Проверенные работы 2026 года, прямо влияющие на выбор RQ

| Работа / подтверждённый статус | Где и как решает | Следствие для текущих линий |
|---|---|---|
| **TRIM-KV / Cache What Lasts** — ICLR 2026 | Учится gate retention на создании token-state, затем evicts online при превышении бюджета; gate distills from frozen LLM и требует fine-tuning. [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c3887741ee4e655494770be95303383f-Abstract-Conference.html) | «Learned online retention gate» уже не свободный novelty claim; это не лёгкий training-free baseline. |
| **Behavior-Preserving KV Cache Compression** — EMNLP 2026 | Training-free scoring через изменение next-token distribution / KL к full-cache модели из pre-eviction statistics; paper охватывает prefill-time и generation-time compression, matched retained-KV budgets, с дополнительной стоимостью scoring. [ACL Anthology](https://aclanthology.org/2026.emnlp-main.2010/) | Охватывает output-aware eviction и оба этапа; сравнение требует учесть compression-time cost, не только качество после pruning. |
| **TriAttention** — ICML 2026 | Query-independent score из pre-RoPE Q/K concentration, trigonometric distance preference и norm signal; авторский arXiv-текст описывает периодический pruning во время decode (обычно каждые 128 новых tokens). [ICML poster](https://icml.cc/virtual/2026/poster/66741), [paper](https://arxiv.org/abs/2604.04921) | Свежий query-agnostic online baseline; нужны calibration/stats. Нельзя заявлять novelty за «без attention-score scoring» или periodic decode pruning. Инженерное описание compaction в блоге NVIDIA — first-party объяснение, не независимое воспроизведение. |
| **PagedEviction** — Findings of EACL 2026 | VLLM/PagedAttention, block-aligned eviction; paper описывает prefill token pruning и decode eviction полных страниц, когда заполняется текущий блок, со score proxy из KV. [ACL Anthology](https://aclanthology.org/2026.findings-eacl.168/) | Физически освобождать целые page/block и снижать фрагментацию уже изучено; перенос на llama.cpp — новая интеграция, не новый общий принцип. |
| **Forget Without Compromise: Nexus Sampling** — EMNLP 2026 | Streaming fixed-budget eviction: iterative walk по direct-attention scores плюс weighted reservoir sampling вместо deterministic top-K. [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1642/) | Актуальный online baseline для retrieval-heavy/streaming setting; random sampling нельзя считать эквивалентом его scoring или reservoir rule. |
| **TideKV** — Journal of Systems Architecture, 2026 | Layer-major chunked prefill с eviction на границе слоя: каждый слой видит весь prompt, ограничен пик конструкции cache; это prefill scheduling, не decode-time budget policy. [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1383762126003541) | Нельзя смешивать prefill-peak eviction/scheduling с online decode eviction; релевантно отдельному вопросу о construction peak. |
| **Trust the Mass / ContourKV** — принято на Workshop on Foundations of Efficient Deep Learning, NeurIPS 2026 (arXiv v3) | Сопоставляет маскированное применение и физически enforced cache budget; авторы сообщают, что enforcement и видимость query могут резко менять выводы. [arXiv](https://arxiv.org/abs/2608.25230) | Усиливает требование проверять фактический retained budget и query visibility; workshop/preprint не следует описывать как main-track NeurIPS paper. |

Все результаты в строках выше — результаты соответствующих авторов в их собственных setting’ах. Они не являются общей сравнительной таблицей и не подтверждают работу любого из этих методов в данном репозитории.

### 2.2. Логическое удаление, fixed capacity и VRAM claim

| Механизм/уровень | Что происходит | Роль в system study |
|---|---|---|
| Логическая KV cell / mask | Attention перестаёт читать выбранный token, но tensor/buffer не меняет размер. | Negative control: при allocation `C` retained count `B` само по себе не снижает VRAM. |
| Fixed `B` CUDA allocation с момента создания | Cache buffer сразу создан под физическую ёмкость `B`; при overflow slots переиспользуются, общий KV backing не растёт с длиной потока. | **Primary treatment:** уменьшает реальную KV allocation и потенциально end-to-end peak уже в prefill. Нужно доказать отсутствие скрытого `C`-sized cache и sequence-length-proportional graph/workspace. |
| Block в фиксированном serving pool | Освобождённый block возвращён free-list и может быть выдан другому запросу, но общий pool allocation остаётся. | Само по себе не подтверждает снижение peak VRAM для одного workload; может улучшать multi-request utilization — это другой endpoint. |
| Backend buffer free / VMM decommit | Реальный CUDA allocation уничтожен или physical pages decommitted. | Не требуется при fixed-`B`-from-start design. Нужно только для отдельного runtime-reclaim вопроса; device-level delta всё равно измерять синхронно. |

При fixed budget `B` KV allocation постоянна с создания cache; она не должна освобождаться/падать на каждом token. Primary endpoint — **end-to-end peak VRAM и fit на целевом memory tier**, вместе с `live_KV ≤ B` на каждом prompt/decode write. Для strict budget slot освобождается/замещается до записи нового K/V; transient `B+1` запрещён. Policy timing должен соответствовать реализуемому score, а method variants нельзя выдавать за faithful implementations. Полный prompt обрабатывается под тем же budget; поэтому prefill peak больше не вынесен за границу основного claim.

В исходном checkout `llama_kv_cache` создаёт K/V tensors на `kv_size` и объединяет allocations по buffer type; `seq_rm()` и in-place `compact()` меняют cells/раскладку, но не размеры buffers. CUDA backend выделяет стандартный backend buffer через `cudaMalloc` и освобождает его через `cudaFree`. Детальный локальный audit и ограничения см. [RESEARCH_GAPS_PRELIM.md](RESEARCH_GAPS_PRELIM.md).

**Paged cache не автоматически означает VRAM release.** В upstream [llama.cpp paged-cache discussion #21961](https://github.com/ggml-org/llama.cpp/discussions/21961) описан prototype с block manager и отдельной paged-attention op для лучшей утилизации; статус/merge и то, куда именно возвращаются освобождённые blocks, нужно проверить перед использованием. Это не текущая реализация данного checkout и не доказательство per-request `cudaFree`.

У официального vLLM API есть отдельная `enable_extensible_kv_cache`: virtual address range резервируется, а physical pages коммитятся после warmup. Это полезный allocator design reference, но не online token-eviction baseline и не прямой перенос в llama.cpp. [vLLM cache config](https://docs.vllm.ai/en/stable/api/vllm/config/cache/)

Для CUDA release claims использовать synchronized allocator accounting плюс `cudaMemGetInfo` и process-level NVML как независимую проверку; `cudaMemGetInfo` отражает device-wide snapshot, поэтому нужен эксклюзивный GPU и repeated paired trials. API reference: [CUDA Runtime Memory Management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html). `nvidia-smi`/число occupied cells по отдельности физический reclaim не доказывают.

## 3. Работы, которые ограничивают novelty claims

| Работа | Уже закрывает / предупреждает |
|---|---|
| **SCBench, ICLR 2025** | Lifecycle-постановка: shared context, multi-turn и multi-request. Удаление может хорошо выглядеть на первом вопросе и провалиться на последующих; важны смена attention distribution и повторное использование кеша. [Статья](https://arxiv.org/abs/2412.10319). |
| **The Pitfalls of KV Cache Compression, ACL 2026** | Уже проверяет StreamingLLM, SnapKV, TOVA, H₂O и K-Norm на Llama/Qwen в multi-instruction setting; показывает selective amnesia, eviction bias и эффект порядка инструкций, а также fair eviction. «Eviction bias/инструкции забываются неравномерно» не новый claim без существенно иной постановки или эффекта. [Статья](https://aclanthology.org/2026.acl-long.1926/). |
| **Cache Me If You Can / KV footprint** | Peak/time-aggregated cache occupancy имеет значение; post-fill eviction может скрывать peak prefill; для разных workloads разные методы/операционные точки. Финальный размер кеша в одиночку недостаточен. [Статья](https://arxiv.org/abs/2506.17121). |
| **Query Visibility Changes Rankings: Matched-Budget Audit** | Matched-pair audit 2026 года напрямую сравнивает query-aware и query-agnostic контракты для шести методов и трёх простых controls; обнаружены перестановка рангов и backend/tokenizer pitfalls. «Query visibility меняет результаты» уже сформулировано и проверено как отдельный вклад (пока arXiv preprint). [Статья](https://arxiv.org/abs/2607.11942). |
| **Shared system prompt у агентов** | Декабрьский 2026 preprint отдельно изучает eviction при prefix caching: общий system prompt/инструментальная документация может быть важна, а её удаление не обязательно экономит память на уровне serving-engine. Это узкий agentic workload, но полезное ограничение для system-prompt claims. [Статья](https://arxiv.org/abs/2612.00909). |
| **Risk-Controlled Eviction** | 2026 preprint формализует request-level risk и конечновыборочную сертификацию вместо одного среднего качества. Поэтому «мы учитываем редкие провалы» нужно отличать от обычного report mean accuracy. [Статья](https://arxiv.org/abs/2609.27981). |
| **Who Should Score the Cache?** | Ноябрьский 2026 preprint сообщает, что для query-aware eviction выбор scoring layer влияет на retrieval и может превосходить per-head SnapKV при tight budgets; эффект зависит от task (в open-book QA его не находит). Необходимо фиксировать слой/окно scorer’а. [Статья](https://arxiv.org/abs/2611.02230). |
| **Trust the Mass / ContourKV** | Workshop paper 2026 показывает, что логический retained-token budget и реально освобождённые bytes могут расходиться из-за масок/padding/nonuniform per-head storage; также matched budget и видимость вопроса влияют на измеренные разрывы. [Статья](https://arxiv.org/abs/2608.25230). |

**Практический вывод:** novelty нельзя обосновать просто тем, что «сравним несколько методов», «query visibility важна», «измерим KV memory» или «проверим разные задачи». Выбранная работа — system study, а не новая policy; её потенциально отличимый вопрос — end-to-end запуск long-context workload с physical capacity `B` **до первого prompt token**, под строгим budget во время prefill и decode, с реальным target-VRAM fit и quality non-inferiority. Это пока candidate systems gap: нужно проверить, насколько точно его уже закрывают serving systems и streaming-cache papers; до такой проверки не заявлять novelty.

## 4. Shortlist baseline’ов по типу исследования

### A. Выбранный вопрос — fixed-`B` online eviction с первого prompt token

Задача — сравнить retention policies при одном и том же **physical KV budget**, действующем на prefill и decode, отдельно от full-cache anchor и logical-only control.

**Policy shortlist (все варианты должны поддерживать budget from token 1; single stream, `n_ubatch=1` для feasibility):**
1. Full cache `C` — quality reference и memory-fit baseline.
2. Random exact-`B`, фиксированные seeds — простейший eviction control.
3. Recent/sliding-window и sink+recent (StreamingLLM-like) — позиционные controls.
4. H₂O или Scissorhands — historical-attention online family.
5. Один современный streaming comparator, например InertiaKV(-Lazy) или Nexus Sampling, после сверки timing, refresh, score inputs и physical budget.
6. TOVA можно включить, если faithfully реализуем attention-current-query timing при strict pre-write/write-slot contract; иначе тестировать явно подписанный variant.

Поскольку часть опубликованных методов обычно сжимает cache после prefill, не все автоматически сопоставимы с policy, которая evicts во время prompt ingestion. Для каждого метода точно зафиксировать phase, query visibility, score update, protected spans и mapping на `B`; если переписываем timing/semantics — называть method variant. Не делать вывод о всём семействе по одному варианту.

**Storage/system controls:**
- oversized `C` allocation + та же logical eviction до `B` — negative system control: retained count ограничен, физическая allocation остаётся большой;
- fixed-`B` allocation до prefill — primary treatment;
- для честного сравнения policy использовать одинаковые model/backend/dtype, workload и physical bytes; фиксировать memory overhead scorer/metadata отдельно.

Primary comparison — quality-versus-`B` curves и минимальный `B*` на каждом policy, проходящий non-inferiority gate; system result — end-to-end peak и fit целевого VRAM budget. Это **systems evaluation**, не claim о новой policy.

**Расширение только при ресурсе/мотивации:** Behavior-Preserving KV Cache Compression как дорогой output-KL scorer; PRKV/KVP как global/learned utility family; OBCache как score replacement. DuoAttention/PruLong — отдельный hybrid/head-allocation ряд, не token-level baseline.

### B. Если основной вопрос — одноразовое prefill eviction / reusable compressed cache

**Минимальный обязательный набор:** Full; random; sink+recent; SnapKV; Ada-SnapKV (или другой заранее выбранный adaptive SnapKV); один attention-free query-agnostic baseline (KeyDiff); один query-agnostic/future-utility scorer (KVzip, Fast KVzip или Expected Attention, если соответствующая версия/веса доступны).

**В расширенный набор:** PyramidKV/Ada-PyramidKV; OBCache; Behavior-Preserving KV Cache Compression (с отдельным scoring cost). TideKV добавлять только если RQ включает construction-time peak и layer-major chunked prefill: он меняет расписание prefill, а не является обычным post-prefill selector. Для системного вывода отдельно измерить cost prefill/scoring, peak memory и physical cache bytes. Если оценивается только один будущий query и он виден scorer’у, это query-aware contract; не называть результат reusable cache.

### C. Что не является сопоставимым прямым baseline

- `random`, `oldest-delete`, `newest-delete`, `K-zero`, `V-zero` — полезные controls/ablation, но это не H₂O/TOVA/StreamingLLM/SnapKV.
- Decode-time methods и post-fill scorers нельзя слить в один leaderboard без раздельной маркировки phase, query visibility, scoring overhead и lifecycle memory.
- Метод с выбором per-head маски нельзя считать физически budget-matched, пока реально не доказано освобождение соответствующих cache buffers.
- Не следует сравнивать raw latency/peak memory численно между статьями, если model, backend, GPU, dtype, context/output length и serving engine различаются.

## 5. Минимальный протокол честного сравнения

1. **Фиксировать deployment contract:** physical KV capacity `B` создаётся до первого prompt token; тот же cap действует на prefill и decode. Указать logical max positions/context length, prompt/output lengths, `n_ubatch`, query visibility и момент принятия eviction decision.
2. **Один target model / revision, backend, dtype/weight quantization, prompt/output tokens и decoding settings.** Межмодельные результаты показывать отдельно; model-family confounds не смешивать с эффектом метода.
3. **Бюджет:** matched physical KV bytes, а не только logical retained tokens; учитывать K/V dtype, layer/head layout, sinks, protected spans, metadata, padding/masks и scorer memory. Для per-head методов привести суммарный footprint.
4. **Качество:** цель — сохранить, не улучшить качество. Заранее задать non-inferiority margin `δ` к full-cache reference и проверить paired instances (нижняя граница CI для `Q_B − Q_full` выше `−δ`). Указать task metrics, разрез по prompt/output lengths и типам задач, seeds/CI; не объявлять preservation без metric и `δ`.
5. **Ресурсы:** измерять end-to-end peak VRAM от model/cache initialization до конца decode, а не только post-prefill snapshot; отдельно логировать KV bytes, weights, graph/workspace, process NVML и synchronized `cudaMemGetInfo`. Проверять fit на target GPU или reproducible memory cap. Учитывать scorer cost, prefill/decode throughput, inter-token latency и одинаковую workload; internal pool free blocks не равны lower peak VRAM.
6. **Корректность:** подтверждать, что fixed-`B` allocation создана до prefill, cache shape не растёт с prompt length, исходные positions корректны, `live_KV ≤ B` на каждом write, transient `B+1` отсутствует, а при no-eviction control logits соответствуют full cache.
7. **Статистика:** заранее определить primary metric/RQ; matched inputs; paired bootstrap или соответствующий paired test; не выбирать лучший seed/бюджет на test split.

## 6. Вывод для следующего этапа

Выбран scope: **fixed physical KV capacity `B` from before first prompt token, online eviction during prompt prefill and decode**. Цель — найти для каждой policy минимальное проверенное B с non-inferior качеством к full-cache reference; quality improvement не заявляется. Hard budget включает current K/V write, transient `B+1` запрещён. Пользователь выбрал **system study с известными baselines**, не новую eviction policy. Прежняя turn-boundary линия `contextlab_cpp` снята. В `kv_ablation/` legacy fraction pilots сохранены, добавлен отдельный `fixed_budget_online` mode; он пока компилируется, но не прошёл real-model inference/CUDA/GPU proof.

Primary analysis — для каждой policy `m` определить `B*_m = min{B: non-inferiority к full cache проходит при заранее заданной metric/margin δ}` и сравнить memory/latency при этих `B*`; не максимизировать quality и не заявлять quality superiority. Открыты: target VRAM/memory cap, модель/workload, B-sweep, metric/δ, confidence/decision procedure, shortlist из 2–4 online policies и faithful timing каждого. Главный system acceptance — показать, что full-cache reference не помещается в целевой budget, а fixed-B run проходит prompt+decode при `live_KV ≤ B`, достигает quality non-inferiority и даёт меньший end-to-end peak. Нужны также latency/throughput costs. Основную кампанию не запускать до фиксации протокола/target/baseline/benchmark, реального slot-reuse/correctness smoke и успешного isolated GPU proof.

Полный source audit и acceptance gate: [RESEARCH_GAPS_PRELIM.md](RESEARCH_GAPS_PRELIM.md).

