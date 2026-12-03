# Живая сцена Галагерна в Unity

Том `LiveDesktop.gal` содержит Yae-атлас `@根木`. Галагерн принимает `作图置` через локальный именованный канал Windows, читает обновлённый атлас из VRAM и сразу отправляет версию подписчикам по тому же каналу. Unity принимает данные в фоновой задаче и использует последнюю полученную версию в следующем `Update`. Камера сохраняет позицию. Новый подписчик сразу получает текущий атлас, отдельный процесс Галагерна продолжает работать после закрытия Unity.

Публикуется 576 ячеек из четырёх плоскостей `高:u8,红:u8,绿:u8,蓝:u8`. Нулевая высота освобождает ячейку. Атлас проходит через RAM, Unity строит меш на CPU. Путь с общим графическим ресурсом CUDA–D3D12 требует отдельной интеграции. Точка восстановления создаётся явно командой `通盘存`. При завершении моста изменения после последнего сохранения теряются.

## Сборка

Из корня репозитория с Unity 6000.3.29f1 и Windows Build Support.

```powershell
rustup toolchain install nightly-2026-02-11 --profile minimal --component rust-src
cargo build --locked --release --bin yae --example galagern_desktop --example galagern_desktop_host
$player = & demos/galagern-desktop/build.ps1
```

## Сеанс Галагерна

В отдельном терминале из корня репозитория.

```powershell
$volume = Join-Path (Get-Location).Path 'target/galagern-desktop/LiveDesktop.gal'
& .\target\release\examples\galagern_desktop.exe 开桥 .\target\release\yae.exe $volume
```

Дождаться строки с `@根木`. Для стенда используется отдельный `.gal`. Имя канала по умолчанию — `galagern-live-desktop`. Для нескольких независимых сеансов задать одинаковый `GALAGERN_PIPE` в терминалах моста и команд, а также при запуске соответствующего Unity-клиента.

Для обычного запуска Windows можно открыть `target/release/examples/galagern_desktop_host.exe` из проводника. Он запускает тот же мост без терминала с томом `target/galagern-desktop/LiveDesktop.gal`. Ошибка запуска записывается в `target/galagern-desktop/host-error.log`. Запускать хост, управляющую CLI и Unity в одной Windows-сессии с доступом к одному именованному каналу.

## Запуск и изменение сцены

Запустить Player по пути из `$player`. Сборка создаёт отдельную папку под `target/galagern-desktop` и записывает хеши отгрузки в `artifacts.json`. WASD перемещает камеру, правая кнопка мыши поворачивает её, Q/E меняют высоту, R возвращает обзор. Из второго терминала изменить рельеф и палитру, пока окно открыто.

```powershell
& .\target\release\examples\galagern_desktop.exe 演景 1 | Out-Null
& .\target\release\examples\galagern_desktop.exe 演景 2 | Out-Null
& .\target\release\examples\galagern_desktop.exe 通盘存 | Out-Null
```

`演景` формирует образец. Для произвольного атласа передать одну строку `作图置 @根木 24x24 高:u8,红:u8,绿:u8,蓝:u8 HEX`. Данные в `HEX` идут плоскостями слева направо, по 576 байт на плоскость.

Можно закрыть Unity Player, продолжить отправлять DAO-команды в запущенный сервер и снова открыть игру. При подключении Player сразу получает последнюю версию атласа. После перезапуска сервера загружается последняя контрольная точка `通盘存`.

Редактируемый проект находится в `demos/galagern-desktop/Unity`. Открыть сцену через **Galagern → Open Live Desktop** и нажать Play. Имя канала можно передать аргументом `-galagern-pipe`. Опциональный аргумент `-galagern-capture` принимает каталог для PNG.

Журнал Unity отмечает `GALAGERN_APPLIED`. Поле `receive_ms` измеряет время от публикации готового атласа в Rust до приёма в Unity, `apply_ms` — до применения меша на главном потоке. `GALAGERN_FRAME_READY` отмечает конец рендеринга кадра в Unity, до физического вывода на монитор. Первая версия после подключения помечается `replay=true`.

## Спиральная волна

Собрать ядро, мост и программу волны из одной ревизии:

```powershell
$env:YAE_GALAGERN_GPU_TOOLCHAIN = 'nightly-2026-02-11'
cargo build --locked --release --bin yae --example galagern_desktop --example galagern_desktop_host --example galagern_desktop_wave
```

После запуска нового моста и Unity Player:

```powershell
& .\target\release\examples\galagern_desktop_wave.exe
```

В течение 35 секунд программа отправляет `作图波 @根木 <миллисекунды>` с целевой частотой 60 раз в секунду. Ядро Галагерна параллельно вычисляет 576 ячеек и записывает четыре плоскости прямо в атлас в VRAM. Высота складывается из спиральной и диагональной волн. Палитра меняется вместе с гребнями. При отставании программа переходит к текущему времени. Мост читает готовый атлас для подписки Unity, которая отображает версии с прежней камерой. Сохранение тома вызывается отдельно. Число принятых версий записывается в `galagern_desktop_wave.log` рядом с исполняемым файлом.

Один кадр волны можно запросить напрямую через тот же канал:

```powershell
$env:GALAGERN_PIPE = 'galagern-live-desktop'
& .\target\release\examples\galagern_desktop.exe '作图波 @根木 1500'
```

## Какой код использовать

| Задача | Точка входа |
| --- | --- |
| Запуск отдельного локального сервера и загрузка `.gal` | [`galagern_desktop_host.rs`](../../examples/galagern_desktop_host.rs), затем `serve_on` в [`galagern_desktop.rs`](../../examples/galagern_desktop.rs) |
| Отправка команды из инструмента | `exchange_on` в [`galagern_desktop.rs`](../../examples/galagern_desktop.rs) отправляет одну строку UTF-8 в именованный канал и читает одну строку JSON. Этот локальный интерфейс можно обернуть в MCP-инструмент. |
| Добавление вычисления на GPU | Дерево команд в [`dao.rs`](../../galagern/device/src/dao.rs), ветка `AtlasWave` в [`system.rs`](../../galagern/device/src/system.rs), подготовка и расчёт в [`wave.rs`](../../galagern/device/src/wave.rs). `launch_wave` в [`os.rs`](../../src/native/galagern/os.rs) запускает подготовку и запись атласа одним графом CUDA. |
| Управление временем спиральной волны | [`galagern_desktop_wave.rs`](../../examples/galagern_desktop_wave.rs) задаёт время. `演景` в мосту генерирует статичные образцы на CPU для первоначальной сцены. |
| Приём версий, меш, камера и отметка конца кадра | `AtlasSubscription`, `Receive`, `Navigate` и `FinishFrame` в [`LiveDesktop.cs`](Unity/Assets/LiveDesktop.cs) |

Player отображает один атлас `@根木`. Каждая из 576 ячеек задаёт высоту и цвет одной колонны. Нулевая высота убирает колонну. Для независимых анимаций можно хранить фазу и тип движения по ячейкам и вычислять их параллельно в GPU-ядре. Для объектов с отдельными координатами, идентификаторами и событиями потребуется расширить формат сцены и подписку клиента. При частых обновлениях Player берёт свежую версию, поэтому число готовых кадров может быть меньше числа принятых DAO-команд.

## Замер от команды до кадра

Запустить Player с `-logFile <путь>` и с именем канала сервера. На время замера остановить другие обновления мира. Из корня Yae:

```powershell
$galagernLog = 'target/galagern-desktop/live-world-player.log'
python -B -X utf8 demos/galagern-desktop/measure_command_to_frame.py galagern-live-world $galagernLog --mode gpu-wave
python -B -X utf8 demos/galagern-desktop/measure_command_to_frame.py galagern-live-world $galagernLog --mode cpu-upload
```

Один замер начинается перед открытием канала для DAO-команды. Мост ставит отметку QPC после выполнения команды и чтения атласа. Player ставит отметку конца кадра по той же шкале времени. Скрипт сопоставляет записи по версии, ждёт готового кадра перед каждой новой командой и в конце возвращает исходное содержимое атласа. По умолчанию выполняются 4 прогрева и 24 замера. Режим `cpu-upload` заранее готовит кадры той же волны на одном потоке CPU и измеряет прежний путь отправки полного атласа. Время подготовки CPU-кадров, запуск приложения и физический показ на мониторе лежат за границами замера.

## Прямое подключение Unity к VRAM

Для режима общей текстуры нужны Unity 6000.3, Windows x64, D3D12, CUDA Toolkit, Visual Studio C++ Build Tools и один физический GPU для обоих процессов. Из корня Yae собрать отдельный Player и сервер.

```powershell
$env:YAE_GALAGERN_GPU_TOOLCHAIN = 'nightly-2026-02-11'
cargo build --locked --release --target-dir target/direct-vram --bin yae --example galagern_desktop --example galagern_desktop_host --example galagern_desktop_wave
$gpuPlayer = & .\demos\galagern-desktop\build.ps1 -GpuBridge -OutputDirectory target/galagern-gpu-player
```

Сборка складывает `GalagernGpuBridge.dll` рядом с Player и в комплект плагинов самого Player. При сборке только C# и шейдера можно использовать существующую DLL через `-GpuPlugin <путь>`. Для запуска взять отдельный том и имя канала.

```powershell
$release = (Resolve-Path 'target/direct-vram/release').Path
$gpuStage = Split-Path -Parent (Split-Path -Parent $gpuPlayer)
$env:GALAGERN_PIPE = 'galagern-direct-vram'
$world = Join-Path $gpuStage 'LiveGpuWorld.gal'
$plugin = Join-Path $gpuStage 'GalagernGpuBridge.dll'
$log = Join-Path $gpuStage 'live-gpu-player.log'
Start-Process "$release/examples/galagern_desktop_host.exe" -WindowStyle Hidden -ArgumentList @(
    ('"{0}"' -f $world), $env:GALAGERN_PIPE, ('"{0}"' -f $plugin))
Start-Process $gpuPlayer -ArgumentList @(
    '-force-d3d12', '-galagern-gpu', '-galagern-pipe', $env:GALAGERN_PIPE, '-logFile', ('"{0}"' -f $log))
& "$release/examples/galagern_desktop.exe" '作图波 @根木 750'
```

Дождаться `Published on GPU` в окне. `GALAGERN_GPU_CONNECTED` показывает, что Player открыл разделяемые ресурсы, а `GALAGERN_FRAME_READY` отмечает новую версию в готовом кадре. После закрытия Player сервер продолжает принимать DAO-команды. При новом подключении создаётся новый набор текстур, и Player получает свежую версию того же мира. В одном сеансе сервера предусмотрен один GPU-клиент.

GPU упаковывает четыре плоскости резидентного атласа в RGBA8, где альфа хранит высоту. CUDA копирует 2304 байта между ресурсами GPU. Unity оборачивает общую текстуру через `Texture2D.CreateExternalTexture` и читает её в вершинном шейдере. Меш строится один раз. Мост отдаёт метаданные и версию. Для готовности CUDA сервер ждёт завершения своего потока. Unity возвращает слот в работу только после прохождения графического fence. Три слота позволяют держать текущую текстуру, готовить следующую и дожидаться освобождения предыдущей. Явные диагностические чтения DAO и сохранение тома по-прежнему могут переносить данные в RAM.

Исходники пути данных находятся в [ядре упаковки](../../galagern/device/src/display.rs), [адаптере CUDA](../../src/native/galagern/display.rs), [DLL D3D12](interop/live_bridge.cpp), [адаптере Unity](Unity/Assets/LiveDesktop.Gpu.cs) и [шейдере атласа](Unity/Assets/Resources/AtlasGpu.shader).

### Приёмка графического моста

Мост рассчитан на доверенные локальные процессы в одной Windows-сессии. Именованный канал использует стандартный дескриптор безопасности Windows и отклоняет удалённых клиентов. Запрос занимает одну строку UTF-8 длиной до 8192 байт вместе с переводом строки. Интерфейс демонстрации состоит из команд для одного тестового атласа, подписки и обмена `GPUOPEN` / `GPUCOPY <prefix> <slot>`. Схема сообщений и DLL поставляются из одной ревизии Yae. Значение `prefix` обозначает поколение набора текстур, идентификатор слота лежит в диапазоне от 0 до 2.

На отдельном тестовом томе проверь перекрывающиеся подключения и смену текстур.

1. Подключи Player A. Отправь волну, сверь возросшую версию в `GALAGERN_FRAME_READY` и сохрани условие сравнения кадра.
2. Открой Player B на том же канале. Последний успешный `GPUOPEN` меняет активный префикс. Любой `GPUCOPY` со старым префиксом должен вернуть ошибку. Автоповтор Player A может снова запросить новый префикс. Приёмочный сценарий для двух клиентов использует управляемые попытки подключения по очереди.
3. Закрой первый Player и отправь ещё одну волну. Переподключи оставшийся Player и сверь, что принята текущая версия. При смене набора ресурсов старая текстура снимается с материала и живёт до сигнала графического fence. Для проверки освобождения сделай трассу D3D12/CUDA и сверь, что после сигнала ссылки на прежние текстуры исчезают.
4. Закрой Player, сохрани отдельный том, перезапусти сервер и снова подключи Player. Сверь значения восстановленного атласа с контрольными значениями до закрытия.

На отдельном томе можно измерить весь путь от команды до кадра. Этот запуск меняет фазу волны в тестовом мире и проверяет, что публикации содержат только метаданные.

```powershell
python -B -X utf8 demos/galagern-desktop/measure_command_to_frame.py galagern-direct-vram $log --mode shared-vram
```

## Спираль как программа по адресу DAO

Сборщик [`galagern_spiral_program.rs`](../../examples/galagern_spiral_program.rs) формирует карту вычислительных узлов. Индекс ячейки — ID узла. Плоскости `令:u32`, `左:u32`, `右:u32`, `参:u32`, `出:u32` задают операцию, её входные ссылки, параметр и номер выходного слоя. При первом вызове на GPU проверяются типы, ссылки и выходы. Проверенная карта остаётся в VRAM и переиспользуется до изменения версии объекта. Каждый GPU-поток вычисляет значения одной ячейки готового атласа.

Для сравнения собрать ядро и команды из одной ревизии. Для первой установки подготовить отдельную копию тома LiveDesktop и сохранить карту до запуска сервера.

```powershell
$env:YAE_GALAGERN_GPU_TOOLCHAIN = 'nightly-2026-02-11'
cargo build --locked --release --target-dir target/spiral-program --bin yae --example galagern_desktop --example galagern_desktop_host --example galagern_desktop_wave --example galagern_spiral_program
$release = (Resolve-Path 'target/spiral-program/release').Path
$stage = (New-Item -ItemType Directory -Path 'target/galagern-spiral-program' -Force).FullName
$world = Join-Path $stage 'SpiralProgram.gal'
if (Test-Path -LiteralPath $world) { throw 'Choose a new path for the test world' }
Copy-Item -LiteralPath (Join-Path $gpuStage 'LiveGpuWorld.gal') -Destination $world
$created = @('作址生 @根木 波程', '通盘存') | & "$release/yae.exe" galagern 通盘开 $world
$program = ($created[0] | ConvertFrom-Json).地址
$install = & "$release/examples/galagern_spiral_program.exe" $program
@($install, "算图程 $program @根木 1500", '通盘存') | & "$release/yae.exe" galagern 通盘开 $world
```

Запустить новый сервер с DLL общей текстуры и тем же томом. В Unity Player подключиться к каналу этого сервера. Обе команды обновляют `@根木` и проходят одним путём до шейдера. `作图波 @根木 1500` вызывает встроенное ядро. `算图程 <адрес программы> @根木 1500` исполняет сохранённую карту узлов.

```powershell
$env:GALAGERN_PIPE = 'galagern-spiral-program'
$plugin = Join-Path $gpuStage 'GalagernGpuBridge.dll'
$log = Join-Path $stage 'live-player.log'
Start-Process "$release/examples/galagern_desktop_host.exe" -WindowStyle Hidden -ArgumentList @(
    ('"{0}"' -f $world), $env:GALAGERN_PIPE, ('"{0}"' -f $plugin))
Start-Process $gpuPlayer -ArgumentList @(
    '-force-d3d12', '-galagern-gpu', '-galagern-pipe', $env:GALAGERN_PIPE, '-logFile', ('"{0}"' -f $log))
```

После подключения Player:

```powershell
& "$release/examples/galagern_desktop.exe" "算图程 $program @根木 1500"
python -B -X utf8 demos/galagern-desktop/measure_command_to_frame.py $env:GALAGERN_PIPE $log --mode shared-vram --samples 64
python -B -X utf8 demos/galagern-desktop/measure_command_to_frame.py $env:GALAGERN_PIPE $log --mode shared-vram --samples 64 --program $program
& "$release/examples/galagern_desktop_wave.exe" $env:GALAGERN_PIPE $program
```
