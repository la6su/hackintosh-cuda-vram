# Сборка FA256 и возврат к MMQ

Нужен отдельный клон. Команды рассчитаны на Bash из его корня. Обновлять EFI или системные библиотеки не нужно. [Риски длительных запусков](../RESULTS.md) относятся и к этому эксперименту.

## 1. Проверь совместимость

Патч рассчитан на Intel Mac, llama.cpp b12921, один процесс, CUDA0, один поток запуска и одну последовательность. Он читает указатель на первый CUDA stream по смещению **40 байт** в контексте плагина Mac libc++ и проверяет его через cuStreamGetFlags. Смещение зависит от ABI. При несовпадении хэша плагина остановись и перепроверь структуру контекста.

Формы ограничены Q FP32, K/V FP16, 16 голов Q и 4 KV, D=256, плотная маска FP16, до 256 запросов на микробатч и 33 024 KV. Нет поддержки bias, softcap, sinks и индексации строк. При неподдерживаемой форме экспериментальный процесс может аварийно завершиться. Автоматического переключения на CPU нет.

```bash
set -eu
python3 q9-ada/check.py
python3 q9-fa/check.py
```

## 2. Собери ядро

На машине с CUDA Toolkit нужен только [fa.cu](fa.cu). Проверенная сборка использовала nvcc 13.5.79. Локальное имя файла сохранено для сравнения бинарников.

```bash
(
  cd q9-fa
  nvcc -O3 -std=c++17 -Xptxas=-v -arch=sm_89 --cubin fa.cu -o fa.cubin
  shasum -a 256 fa.cubin
)
```

Перенеси полученный файл в `q9-fa/fa.cubin` на Mac. SHA-256 проверенной версии равен `650f77f67b68d28484b2bcfad611a0cb2c58c6ac541cf9b60cf6d62a6f6a5249`. При другой версии компилятора результат может измениться. В таком случае отдельно проверяй новую сборку.

## 3. Подключи ggml

Выполни [сборку Q9 Ada](../q9-ada/BUILD.md) для варианта B с MMQ, включая sampler.patch и ядра fuse, duo, r16capv4 и vec. Оставь исходники llama.cpp в deps/llama.cpp. Если собираешь оба этапа сразу, первую сборку llama.cpp можно отложить до применения патча ниже.

```bash
git -C deps/llama.cpp apply --check ../../q9-fa/backend.patch
git -C deps/llama.cpp apply ../../q9-fa/backend.patch
cp q9-fa/fa.inc deps/llama.cpp/ggml/src/fa.inc
./build-llama.sh
clang++ -O3 -march=native -std=c++20 -Isource/cuda/include q9-fa/micro.cpp \
  -Lbuild -lcuda_nvk -Wl,-rpath,"$PWD/build" -o build/fa-micro
```

При публикации проверены применение патча, пересборка цели ggml-base и компиляция микротеста. Бинарник ядра пересобран и совпал побайтно. Числа производительности получены ранее на стенде с отдельной сборкой ggml-base. В репозитории нет готовых бинарников.

## 4. Проверь ядро и запускай в отдельном окружении

На свободной GPU начни с микротеста. Он требует явного включения, не загружает модель и проверяет 17 наборов параметров, включая длину 32К. Самостоятельно он не контролирует температуру и занятость других карт.

```bash
source ./env.sh
plugin="$ada/bin/libggml-cuda.dylib"
echo "5970259e13c2088e46ee70bccbcc3ffe65f51a2d77507d6e57f0fbcada8f4531  $plugin" | shasum -a 256 -c -
echo "650f77f67b68d28484b2bcfad611a0cb2c58c6ac541cf9b60cf6d62a6f6a5249  q9-fa/fa.cubin" | shasum -a 256 -c -
export NVK_CUDA_REUSE_WEIGHTS=1 NVK_RMS8=1 NVK_Q9_REUSE=1 Q9_DUO=1
export NVK_CUBLAS_GEMM_BATCHED_EX_CUBIN="$PWD/q9-build/vec.cubin"
unset MMQ_DISABLE MMQ_AUDIT NVK_CUDA_KERNEL_PROFILE QFA_TRACE
ALLOW_GPU_TESTS=1 ./build/fa-micro "$PWD/q9-fa/fa.cubin"
```

Ожидается `PASS values=2219008`. После успешного теста задай переменные в том же терминале для нового экземпляра llama-server.

```bash
export QFA_CUBIN="$PWD/q9-fa/fa.cubin"
export QFA_LIB="$PWD/build/libcuda_nvk.dylib"
```

Сначала проверь короткий запрос. Для диагностики задай `QFA_TRACE=1` перед стартом, проверь строки `QFA exec`, устройство CUDA0 и выгрузку всех 34 слоёв на GPU. Для скорости убери трассировку и перезапусти процесс. При штатном завершении строка `QFA complete` содержит счётчики вызовов для нескольких запросов и одиночного токена. Они включают прогрев.

В измеренной серии использовалась модель `Qwen3.8-9B-Q6_K.gguf` с SHA-256 `0f1271373f899912bfe4ea76299af7dd83722d98ea421b0827501c3a2c6da22b`. Параметры локального сервера для сравнения длинных входов приведены ниже. Прогрев был отдельным запросом на 1024 токена.

```text
--offline --no-ui --no-mmproj --device CUDA0 --n-gpu-layers all
--ctx-size 33024 --fit off --parallel 1 --flash-attn on -b 512 -ub 256
--threads 6 --cache-ram 0 --no-context-shift --jinja --reasoning off
--chat-template-kwargs '{"enable_thinking":false}' --verbosity 4 --no-warmup
```

Для возврата к контрольной сборке закрой процесс, выполни `unset QFA_CUBIN QFA_LIB QFA_TRACE` и запусти сервер с `--flash-attn off`. Наличие QFA_CUBIN проверяется при первом обращении, значение 0 не отключает патч. Для полного отката используй прежний клон из чистого терминала.
