# ДЗ-3. MobileNetV3 Small в Triton

Энкодер `timm/mobilenetv3_small_100.lamb_in1k` возвращает 1024 признака из слоя перед классификатором. Ревизия весов закреплена в `export.py`. Перед инференсом RGB-изображение масштабируется по короткой стороне до 256 пикселей, обрезается по центру до 224 × 224 и нормализуется по статистикам ImageNet. [Модель и веса](https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k/tree/94035ab3b043cabc275ae2beb237950616a55587)

## Экспорт и сравнение

Из каталога `homework/03-triton-onnx` установите зависимости в окружение Python 3.13 и запустите экспорт. Версии PyTorch, ONNX Runtime и остальных библиотек закреплены в `requirements.txt`. Скрипт скачивает веса, экспортирует граф с динамическим батчем и выводит максимальные абсолютные ошибки для `B=1` и `B=4` на одном файле ONNX.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python export.py
```

| Батч | Размер выхода | Максимальная абсолютная ошибка |
|---:|---|---:|
| 1 | `[1, 1024]` | `6.437e-06` |
| 4 | `[4, 1024]` | `1.836e-05` |

## Вычисления

`export.py` вызывает THOP на входе `[1, 3, 224, 224]`. Подсчёт включает свёртки, в том числе depthwise и свёртки 1×1 в блоках squeeze-and-excitation. Для этого подсчёта исключены пулинг и BatchNorm. Активации и поэлементные операции в оценку MAC свёрток не входят. Один MAC соответствует двум FLOP.

THOP насчитал 55 486 400 MAC, что соответствует 110 972 800 FLOP для батча из одного изображения.

Для свёртки с `g` группами `FLOP = 2 × B × Hout × Wout × Cout × (Cin/g) × Kh × Kw`. Трафик FP32 равен `4 × (B × Cin × Hin × Win + Cout × (Cin/g) × Kh × Kw + B × Cout × Hout × Wout)` байт. Формула учитывает вход, ядро и выход одного слоя. Смещения, кэш и промежуточные тензоры между слоями в эту оценку не входят.

Стартовый слой меняет `[B, 3, 224, 224]` на `[B, 16, 112, 112]`. Первый depthwise-слой (`g=16`) меняет `[B, 16, 112, 112]` на `[B, 16, 56, 56]`. Последняя свёртка 1×1 после глобального усреднения меняет `[B, 576, 1, 1]` на `[B, 1024, 1, 1]`.

| Слой | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |
|---|---:|---:|---:|---:|---|
| Стартовая 3×3 | 4 | 43352064 | 5621440 | 7,71 | память |
| Стартовая 3×3 | 32 | 346816512 | 44959424 | 7,71 | память |
| Стартовая 3×3 | 128 | 1387266048 | 179832512 | 7,71 | память |
| Стартовая 3×3 | 512 | 5549064192 | 719324864 | 7,71 | память |
| Depthwise 3×3 | 4 | 3612672 | 4014656 | 0,90 | память |
| Depthwise 3×3 | 32 | 28901376 | 32113216 | 0,90 | память |
| Depthwise 3×3 | 128 | 115605504 | 128451136 | 0,90 | память |
| Depthwise 3×3 | 512 | 462422016 | 513802816 | 0,90 | память |
| Последняя 1×1 | 4 | 4718592 | 2384896 | 1,98 | память |
| Последняя 1×1 | 32 | 37748736 | 2564096 | 14,72 | память |
| Последняя 1×1 | 128 | 150994944 | 3178496 | 47,51 | память |
| Последняя 1×1 | 512 | 603979776 | 5636096 | 107,16 | вычисления |

У A10 потолок FP32 равен 31,2 TFLOP/с, а пропускная способность памяти — 600 ГБ/с. Порог составляет 52 FLOP/байт. У последней 1×1 вес одного ядра распределяется между всеми объектами батча, поэтому при `B=512` этот слой по оценке ограничен вычислениями. [Спецификация NVIDIA A10](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/datasheet-new/nvidia-a10-datasheet.pdf)

## Запуск Triton и нагрузка

Соберите образ на базе Triton 25.08 и запустите его на CPU. Скрипт `sanity_check.py` отправляет пять прогревочных запросов и сравнивает следующий результат с локальным ONNX Runtime. Контрольный JPEG в `inputs.json` получен уменьшением исходного изображения из материалов курса. [Исходное фото](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/bee.jpg)

```bash
docker network create hw03-network
docker build -t hw03-triton .
docker run -d --rm --name hw03-triton --network hw03-network \
  --shm-size=256m -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$PWD/model_repository,target=/models,readonly" \
  hw03-triton tritonserver --model-repository=/models
curl -f http://127.0.0.1:8000/v2/models/ensemble/ready
python sanity_check.py

docker run --rm --network hw03-network \
  --mount "type=bind,source=$PWD,target=/work" \
  nvcr.io/nvidia/tritonserver:25.08-py3-sdk \
  perf_analyzer -m ensemble -i http -u hw03-triton:8000 -b 1 \
  --input-data /work/inputs.json --concurrency-range 1:4:3 --percentile=95 \
  -f /work/report/results.csv
docker stop hw03-triton
```

## Статус проверки

С помощью Codex проверены экспорт с закреплёнными весами, совпадение выходов PyTorch и ONNX Runtime, декодирование JPEG и отклонение PNG и некорректного base64. Формат HTTP-запроса и разбор ответа проверены с локальным тестовым сервером.
