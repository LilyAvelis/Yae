# Сборки и передача Yae

## Инструменты и профили

Хостовые сборки используют Rust и Cargo 1.95.0 из [rust-toolchain.toml](../rust-toolchain.toml), зависимости из [Cargo.lock](../Cargo.lock) и PowerShell 7 для сценариев. Windows x64 требует MSVC C++ Build Tools и Windows SDK. Замеряй и записывай версии Windows SDK и MSVC отдельно при передаче бинарных артефактов. Для CLI-сценариев DAO и эталонной проверки YAE1 используй Python x64 3.10.11. Heat Display дополнительно использует NumPy 2.2.6. Для Unity нужен редактор 6000.3.29f1 с Windows Build Support.

| Профиль | Что запускать из корня | Что получается |
| --- | --- | --- |
| Host | `pwsh -File scripts/check.ps1 Host` | Форматирование, Clippy и CPU-тесты. На Windows проверяются все цели Cargo. На Linux проверяются переносимые цели и запускаются тесты устройства и YAE1 на CPU. |
| LinuxCross | `rustup target add x86_64-unknown-linux-musl --toolchain 1.95.0`, затем `pwsh -File scripts/check.ps1 LinuxCross` | Кросс-компиляция CLI, DAO-парсера, форматов DAO и YAE, генераторов пакетов и программ. Графический и NTFS-адаптеры требуют Windows. |
| WindowsCuda | `pwsh -File scripts/check.ps1 WindowsCuda` | Аппаратные тесты YAE1, Галагерна и операций CUDA без запуска окон. |
| WindowsBrowser | `pwsh -File scripts/check.ps1 WindowsBrowser` | Офлайн-тесты HTML, CSS, JS, рендер CUDA и контракты браузерного брокера. Для приёмки живого окружения см. [руководство сети](../demos/galagern-network/README.md) и [локальные сценарии HTML](../demos/galagern-html/README.md). |
| Unity | `pwsh -File demos/galagern-desktop/build.ps1`, с `-GpuBridge` для CUDA–D3D12 | Windows Player. Каждый запуск получает новую папку. Итоговый путь печатается, `artifacts.json` рядом с папкой `Player` содержит список файлов, размеры и SHA-256. |
| Heat | `pwsh -File demos/heat-display/build.ps1` | DLL CUDA–D3D11 в новой папке с `artifacts.json`. Для интерактивного опыта передай путь DLL в [Heat Display](../demos/heat-display/README.md). |

У скрипта проверок есть `-Offline` для заполненного Cargo-кэша и `-TargetDirectory` для независимой сборки. Linux-профили подтверждают форматы и хостовые эталоны. Нативный CUDA-рантайм и вывод CUDA–Vulkan на Linux и NixOS требуют отдельного адаптера и проверки окружения.

## Сборка ядра и проверка бинаря

```powershell
rustup toolchain install nightly-2026-02-11 --profile minimal --component rust-src
$env:YAE_GALAGERN_GPU_ARTIFACT = 'cubin'
cargo build --locked --release --bin yae --target-dir target/handoff
if ($LASTEXITCODE -ne 0) { throw 'Yae build failed' }
$yae = (Resolve-Path 'target/handoff/release/yae.exe').Path
& $yae --build-info
& $yae run first.yae 0 7 10 40
```

Для CPU-профиля задай `YAE_GALAGERN_GPU_ARTIFACT=off`. Для Windows по умолчанию собирается PTX для `sm_120`. Если задана `YAE_GALAGERN_PTXAS`, по умолчанию дополнительно собирается CUBIN. Явное значение `ptx` даёт модуль для JIT, `cubin` добавляет предварительно собранный модуль. Если `YAE_GALAGERN_PTXAS` отсутствует, профиль CUBIN ищет `ptxas` в `PATH`. Ошибка сборки требуемого модуля останавливает Cargo. `YAE_GALAGERN_GPU_TOOLCHAIN` позволяет проверить другой Rust nightly, а сценарий проверки выбирает `nightly-2026-02-11`, коммит Rust `9e79395f9`.

Проверочная версия CUDA Toolkit 13.3.73. Нужен драйвер NVIDIA с поддержкой CUDA 13.3 и compute capability 12.0. Драйвер предоставляет `nvcuda.dll`. При выполнении YAE1 и CUDA C++ требуется NVRTC из Toolkit, включая `nvrtc64_130_0.dll` и `nvrtc-builtins64_133.dll`. Toolkit обнаруживается через `CUDA_PATH` или `nvcc` в `PATH`. Браузерный вывод требует D3D12, а Unity с `-GpuBridge` использует собранную вместе с Player `GalagernGpuBridge.dll`.

`--build-info` выводит целевую платформу и встроенный артефакт `galagern=off|ptx|cubin`. При сборке CUBIN HTML сначала пытается загрузить этот модуль и возвращается к PTX при отказе драйвера. DAO загружает PTX. Контрольные значения YAE1 из 44-байтового `first.yae` для входов `0, 7, 10, 40` равны `20, 20, 22, 82`. Команда `通盘映` использует встроенные Python-модули и Python из `PATH`. Внешними входами остаются путь к снимку `DAOFS001`, путь каталога SQLite и аргументы операции.

## Контракт хостовой проверки DAO

`cargo test --locked --test galagern_device_host` запускает тесты тех же исходников парсера и форматов, которые Rust компилирует в PTX. Для запуска на CPU без Rust nightly задай `YAE_GALAGERN_GPU_ARTIFACT=off`. Штатный `cargo test` тоже включает эту цель. Фактическое выполнение ядер проверяется аппаратными интеграциями из профиля WindowsCuda.

`查命支` показывает корневые знаки `作`, `查`, `算`, `通` в стабильном порядке объявления. Клиенты выбирают ветвь по глифу. `查命义 <команда>` возвращает значение листа из того же каталога. Пустая строка и неизвестная команда на входе парсера имеют статус `UNKNOWN_COMMAND`; пустая строка рабочего CLI пропускается. Неизвестный допустимый префикс справки возвращает пустой список. Некорректный UTF-8 на входе ядра, недостающий аргумент и лишний токен имеют статус `INVALID`. Значения статусов определены в [ABI](../galagern/abi.rs).

## Проверка на новом пути

Передай точный Git-коммит с исходниками или экспорт этого коммита с SHA-256. Архив включает входы, сценарии и lockfile из выбранного дерева. Команда `git ls-tree` сохраняет перечень файлов. Пути рабочих томов, локальные настройки и журналы держи вне исходного архива.

```powershell
$rev = (git rev-parse HEAD).Trim()
$archive = Join-Path ([IO.Path]::GetTempPath()) "yae-$rev.zip"
git archive --format=zip --output $archive $rev
if ($LASTEXITCODE -ne 0) { throw 'git archive failed' }
git -c core.quotepath=false ls-tree -r --name-only $rev |
    Set-Content -LiteralPath "$archive.files.txt" -Encoding utf8
(Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash |
    Set-Content -LiteralPath "$archive.sha256" -Encoding ascii
$expected = (Get-Content -LiteralPath "$archive.sha256" -Raw).Trim()
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expected) {
    throw 'Source archive hash mismatch'
}
$fresh = Join-Path ([IO.Path]::GetTempPath()) "Yae check $([IO.Path]::GetRandomFileName())"
Expand-Archive -LiteralPath $archive -DestinationPath $fresh
Set-Location -LiteralPath $fresh
```

Повтори проверку Host, собери WindowsCuda и выполни команды проверки бинаря. Для тома используй временный файл, запиши атлас 2×2 из [примера DAO](../README.md#galagern-os), сохрани том и проверь те же четыре значения при повторном открытии. Локальный HTML/CSS/JS проверяется профилем WindowsBrowser.

Windows Host также запускает `tests/test_dao_host.py`. Тест переносимости в отдельном временном каталоге оставляет только скопированный EXE, синтетический снимок `DAOFS001`, файл и каталог SQLite. Ответ `通盘映 ... 查物寻` должен содержать разрешённый путь к синтетическому файлу. Отдельно проверяются восстановление кэша после совершённого переноса NTFS и остановка медиа-процесса при тайм-ауте. Чтобы повторить эти три проверки для другого бинаря, выставь `$env:YAE_TEST_EXE = (Resolve-Path $yae).Path` и запусти `python -B -X utf8 tests/test_dao_host.py -v`. WindowsCuda добавляет сверку поиска, сортировки и лимитов CUDA-медиа с CPU. При ручном запуске её включает `YAE_TEST_MEDIA_CUDA=1`.

Для сборки Unity и Heat сопоставь каждый путь и хеш из `artifacts.json` с файлами отгрузки. При передаче приложи дату, ревизию, профиль, команды и фактический итог с границей проверки. Для ускорений используй [карточку замера](../BENCHMARKS.md#как-передавать-результат).

## Отдельная приёмка

Живой HTTPS через WSL, оконный вывод, повторное подключение Unity, смена ресурса с ожидающим fence и активный дисплей Heat относятся к отдельным проверкам на оборудовании. Интерактивный сценарий Unity приведён в [README демо](../demos/galagern-desktop/README.md#приёмка-графического-моста). Результаты замеров, построенные на исторических источниках, живут под датами этих опытов.
