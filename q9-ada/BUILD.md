# Как проверить патчи Q9 на sm_89

Команды выполняются из корня отдельного клона. Нужны зависимости из [основной инструкции](../README.md), Python 3, Git, компилятор C11 и CUDA Toolkit для сборки cubin. Команды ниже не запускают модель и не меняют системные библиотеки.

## 1. Проверка без GPU

```bash
python3 q9-ada/check.py
```

[Тест](test_guard.c) проверяет [условие выбора MMQ](guard.inc) для четырёх разрешённых форм и заведомо неверных аргументов. Python сверяет этот фрагмент с добавленными строками [патча драйвера](driver.patch). Проверка не исполняет CUDA и не моделирует очереди Vulkan.

## 2. Зависимости и порядок патчей

Начни со свежих каталогов `source` (Hackintosh-cuda, ревизия `ab78d40266c9f8a8648a8ea0a1130d64dc78bedb` с уже применённым [device-only-vram.patch](../device-only-vram.patch)) и `deps/llama.cpp` (b12921, до сборки). Нужны также Vulkan-Headers v1.4.350 и пакет sm_89 из v0.2.9. Сохрани другой клон для обычного запуска.

```bash
set -eu
git -C source apply --directory=cuda ../q9-ada/base.patch
git -C source apply --directory=cuda/kernels/cublaslt ../q9-ada/attention.patch
git -C deps/llama.cpp apply ../../q9-ada/sampler.patch
git -C source apply --directory=cuda ../q9-ada/driver.patch
shasum -a 256 source/cuda/backend.c source/cuda/kernels/cublaslt/gemm_batched_ptrarray.cu
```

Для отдельной сборки A пропусти только последнюю команду `git apply`. [Общая база](base.patch) включает повторное использование буфера загрузки, RMSNorm, Q8 и объединение проекций SSM. [CPU-сэмплер](sampler.patch) и [attention](attention.patch) одинаковы у A и B.

| Исходник | SHA-256 |
|---|---|
| A, backend.c | `2ded47d1748b2b985a03a6e72fe7370bc7e7febb00ab0f3d5bd02a15bd8b9d77` |
| B, backend.c | `b46b8141e5709f6a0ac11841f85404201afcf508bb97a8d6a8042256fa36328f` |
| gemm_batched_ptrarray.cu | `ce257e51cfd33632609eb26bbf4d142f88eebd65a5f9dfd57a8af1ff09f22aaa` |

## 3. Сборка CUDA-ядер

На машине с nvcc нужны файлы из предыдущего шага. [Генератор](prepare.py) проверяет SHA-256 исходного `mmq.cuh`, копирует каталог заголовков, выделяет `ada0` и `ada1` с исходным ABI из 29 параметров, затем применяет [mmq.patch](mmq.patch) к полученной копии. Хэши проверяются до и после патча. При несовпадении остановись.

```bash
mkdir q9-build
g=deps/llama.cpp/ggml
python3 q9-ada/prepare.py generate "$g" q9-build/mmq
nvcc -O3 -std=c++17 -arch=sm_89 -DNDEBUG -I"$g/include" -I"$g/src" -Xptxas=-v \
  --cubin q9-build/mmq/entry.cu -o q9-build/r16capv4.cubin
nvcc -O3 -Xptxas=-v -arch=sm_89 --cubin \
  source/cuda/kernels/cublaslt/gemm_batched_ptrarray.cu -o q9-build/vec.cubin
```

Для [fuse.cu](fuse.cu) и [duo.cu](duo.cu) в измеренной сборке использовался NVRTC 12.9 с `--gpu-architecture=sm_89 --std=c++20`, затем `nvrtcGetCUBIN`. Сохрани результаты как `q9-build/fuse.cubin` и `q9-build/duo.cubin`. Если доступен только nvcc, ниже альтернативная сборка. Эквивалентность её бинарников требуется проверить отдельно.

```bash
for kernel in fuse duo; do
  nvcc -std=c++20 -arch=sm_89 --cubin "q9-ada/$kernel.cu" -o "q9-build/$kernel.cubin"
done
shasum -a 256 q9-build/*.cubin
```

## 4. Intel Mac

Перенеси четыре собственных проверенных cubin в `q9-build/` на Mac. Команда `embed` создаёт три новых файла .inc и отказывается перезаписывать существующие. Attention загружается отдельно.

```bash
python3 q9-ada/prepare.py embed q9-build source/cuda
./build.sh
./build-llama.sh
```

Настройки измеренной сборки для отдельного процесса, в дополнение к [env.sh](../env.sh), приведены ниже. Применяй их только в тестовом окружении с проверенной версией плагина. Проверь, что драйвер и библиотека cuBLAS действительно загружены из ожидаемых каталогов.

```bash
source ./env.sh
export NVK_CUDA_REUSE_WEIGHTS=1 NVK_RMS8=1 NVK_Q9_REUSE=1 Q9_DUO=1
export NVK_CUBLAS_GEMM_BATCHED_EX_CUBIN="$PWD/q9-build/vec.cubin"
unset MMQ_DISABLE MMQ_AUDIT NVK_CUDA_KERNEL_PROFILE
```

В [серии](README.md) использовались `--device CUDA0 --n-gpu-layers all --ctx-size 33024 --parallel 1 --fit off --flash-attn off -b 512 -ub 256 --cache-ram 0 --no-context-shift --threads 6 --no-warmup` и явный прогрев 1024 токена. Перед длинными тестами проверь короткий вход, размещение слоёв и запас памяти. На стенде [уже случалась перезагрузка](../RESULTS.md). Локальная обвязка запуска, веса и готовые библиотеки не распространяются.

## Где срабатывает замена и как откатить

Диспетчер привязан к двум конкретным именам символов b12921 и полным микробатчам по 256 токенов. Обычные проекции используют формы (строки, K) = (4096, 4096), (8192, 4096), (4096, 12288). Для gate + up + SwiGLU допустима (12288, 4096). Неподходящие формы идут по исходному пути. При ошибке уже начатого вычисления повторный запуск ядра автоматически не выполняется.

1. В отдельном диагностическом процессе задай `MMQ_AUDIT=1`. Строки `ADA_MMQ` подтверждают выбор ядра. Для замера скорости убери эту переменную и профилирование.
2. Для отмены только замены MMQ задай `MMQ_DISABLE=1` **до запуска нового процесса**. Важен факт наличия переменной, даже значение `0` отключит замену. Для включения используй `unset MMQ_DISABLE`.
3. Для полного отката заверши тестовый процесс и используй прежнюю сборку из чистого терминала. EFI и системные файлы для этих патчей менять не требуется.
