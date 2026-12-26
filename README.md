# Hackintosh CUDA · device-only VRAM

Experimental patch for a 16 GiB RTX 4060 Ti with an 8 GiB BAR1 aperture. The readback test verified 15 GiB across simultaneous allocations. **A long inference run ended in a system restart.** See [results and limitations](RESULTS.md) before running any GPU tests.

[**Muse + DFlash-2 · диалог, 32К и 128К без подсказок**](muse-128k/parity/README.md) — на Mac 30,49 / 47,88 / 34,53 ток/с при тех же выходных ID, что у обычной генерации на Mac. Проверка стабильности прервана перезагрузкой.

[**Muse Glimmer 1.5 · Strata + DFlash-2 на 128К**](muse-128k/README.md) — 142,5 → 203,8 ток/с при извлечении полей из синтетического журнала. Четыре патча, методика и ограничения.

[**Flash Attention 256 на NVK · Qwen 9B, RTX 4060 Ti**](q9-fa/README.md) — на 32К время до первого токена на Intel Mac сократилось с 27,24 до 16,01 с. Ubuntu с FA показала 11,75 с. [Сборка, тесты и откат](q9-fa/BUILD.md).

[Предыдущая серия с выключенным FA](q9-ada/README.md) описывает базовую сборку MMQ и оптимизацию проекций для Ada.

## Что удалось проверить

На Hackintosh с Intel и macOS 26, NullMoth 3.4.1 и Hackintosh-cuda v0.2.9 штатное выделение памяти для Qwen3-14B Q6_K останавливалось на `vkMapMemory`. После [патча](device-only-vram.patch) llama.cpp разместил на CUDA все слои модели (41/41) при контексте 16 384. Для короткого запроса получилось около 21 ток/с. Изменений EFI и системных библиотек не требовалось.

Патч добавляет режим `NVK_CUDA_DEVICE_ONLY=1`. При выделении обычных CUDA-буферов он выбирает тип Vulkan с `DEVICE_LOCAL` и без `HOST_VISIBLE`, пропускает отображение в память CPU и использует промежуточные буферы для передачи данных. Буферы закреплённой памяти CPU сохраняют отображение. Если подходящего типа нет, выделение завершится ошибкой. Размер BAR1 остаётся прежним.

## Сборка библиотеки без запуска GPU

Понадобятся Git и Apple Command Line Tools на x86_64. Выполнять из корня свежего клона. Используется ревизия рантайма sm_89 из VERSION релиза v0.2.9. У пакета и рантайма разные ревизии.

```bash
git init source
git -C source fetch --depth=1 https://github.com/GeekAudio/Hackintosh-cuda.git ab78d40266c9f8a8648a8ea0a1130d64dc78bedb
git -C source checkout --detach FETCH_HEAD
git -C source apply --check ../device-only-vram.patch
git -C source apply ../device-only-vram.patch
git -C source diff --check
git clone --depth 1 --branch v1.4.350 https://github.com/KhronosGroup/Vulkan-Headers.git deps/Vulkan-Headers
./build.sh
```

Результат — `build/libcuda_nvk.dylib`. [build.sh](build.sh) вызывает Makefile с `KERNEL_SM=89`. Для проверки самого патча можно выполнить `shasum -a 256 device-only-vram.patch`. Ожидается `742e6742f6ca7d94b79575b4f321c800cf231ef0bf6aa4be32ec1fee4b5ffeb8`.

## Подготовка llama.cpp

Нужны CMake, Ninja, Python 3 и Intel CPU с AVX2, FMA, F16C и BMI2. Отдельно установи совместимый драйвер NullMoth. Распакуй [Hackintosh-cuda v0.2.9](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.9) в `deps/app/Hackintosh-cuda-v0.2.9`. Проверь, что внутри есть `targets/sm_89/bin/libggml-cuda.so`. Для чтения бюджета нужен системный Vulkan из `/Library/GPUBundles/nvmtl`.

```bash
git clone --depth 1 --branch b12921 https://github.com/ggml-org/llama.cpp.git deps/llama.cpp
./build-llama.sh
./rebuild-budget.sh
```

[Сборка llama.cpp](build-llama.sh) включает динамическую загрузку бэкендов. CUDA-плагин поставляется отдельно в пакете sm_89. [Окружение](env.sh) выбирает локальную библиотеку для дочернего процесса. Чтобы вернуться к штатной сборке, останови экспериментальный процесс и запусти обычный сервер из чистого терминала.

## Тесты

**Риск зависания рабочего стола и потери несохранённых данных.** Команды сборки выше не запускают инференс. Для GPU-тестов нужно явно установить `ALLOW_GPU_TESTS=1` только для выбранного процесса. Проверки ёмкости, длинного запроса и контекста свыше 16 384 дополнительно требуют `ALLOW_STRESS_TESTS=1`. Не запускай сервер и нагрузочные тесты одновременно.

| Файл | Назначение |
|---|---|
| [check.sh](check.sh) | Путь загруженной библиотеки, vector_add, копирование 2D и 3D, заполнение D16 и D32 |
| [capacity.sh](capacity.sh) | Одновременное удержание 14 блоков по 1 ГиБ, с аргументом `15` — 15 блоков. Проверка всех байтов |
| [test.py](test.py) | Короткий запрос, SSE, замер бюджета до и после. Контекст по умолчанию 4096, задаётся через `TEST_CTX` |
| [launch.sh](launch.sh) | Локальный сервер на loopback. Режим `./launch.sh "" bench` запускает pp128 и tg32 |
| [longtest.py](longtest.py) | Незавершённый эксперимент с 98 048 токенами, сравнением CUDA и Vulkan, повторными загрузками и замерами памяти |

Модели хранятся отдельно в `models/Qwen3-14B-Q6_K.gguf` и `models/Qwen3.8-9B-Q6_K.gguf`. Для 14B тест ожидает файл размером 12 121 938 304 байта. Опция `--large-cache` у test.py выбирает 9B и резервирует 98 304 позиции для короткого ввода. Для контроля Vulkan в longtest.py требуется совместимый с b12921 плагин в `deps/app/plugins/vulkan/libggml-vulkan.so`. Свежие журналы создаются в `logs/`. Они могут содержать локальные пути и сведения о системе.

## Гибридный порт Qwengine

[Адаптер](qwengine/port/engine.inc) соединяет исходный сервер и очередь Qwengine с libllama b12921 для GGUF и CUDA-ядром Qwengine для argmax. Логиты на каждом шаге проходят через CPU. Режим ограничен текстовым чатом с жадным выбором токена. Штатный Qwen4 NVFP4 и спекулятивное декодирование не проверялись.

После подготовки llama.cpp и CUDA можно собрать порт. Скрипт загружает NVRTC через утилиту исходного проекта и собирает CUBIN для sm_89.

```bash
git init qwengine/source
git -C qwengine/source fetch --depth=1 https://github.com/satellitedown/qwengine.git b28876c5114f09034f283ceb08b3c7021b4b717d
git -C qwengine/source checkout --detach FETCH_HEAD
./qwengine/port/rebuild.sh
```

[Проверка ядер](qwengine/port/check.sh) отделена от [теста API](qwengine/port/test_server.py). Сервер собран, генерация через API пока не подтверждена. В репозитории сохранены адаптеры и сценарии сборки. Сторонние зависимости, веса, бинарники и исходные логи не включены. Лицензии и уведомления перечислены в [NOTICE](NOTICE).
