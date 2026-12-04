# Локальный runbook

## Запуск модели из демонстрации

Из корня репозитория установите зависимости и запустите Gradio с опубликованным артефактом.

```bash
python -m pip install -e ".[api,demo,semantic]"
python app.py --models models/colab
```

Для проверки через API запустите в другом терминале `SUPPORT_ROUTER_MODELS_DIR=models/colab uvicorn support_router.api:app` и откройте `/ready`. [Примеры запросов](../README.md#quickstart)

## Воспроизведение символьной базовой модели

1. Используйте Python 3.11 и установите зависимости: pip install -e ".[api,demo,dev]".
2. Обучите модель: python -m support_router.train.
3. Проверьте сервис: uvicorn support_router.api:app --host 127.0.0.1 --port 8000.
4. Откройте /health, /ready и /docs.
5. Для локального интерфейса запустите python app.py.

Обучение сначала сверяет SHA-256 исходного CSV, проверяет оригинальные метки, строит group-aware splits, калибрует вероятности на отдельной части и сохраняет intent-артефакт с паспортом и метриками validation. После обучения можно собрать Docker-образ через `docker compose up --build`. Для отдельной оценки сохранённой модели на внутреннем test используйте `python -m support_router.train --evaluate-test` после фиксации эксперимента.

## Диагностика

- /health отвечает 200, если HTTP-процесс работает.
- /ready отвечает 503, если модель отсутствует или проверка артефакта не прошла.
- Отказ загрузки модели: проверьте intent_classifier.joblib, intent_classifier_meta.json, версию sklearn и хеш decision code.
- OOD и MANUAL_REVIEW — классификационные статусы; их нельзя превращать во внешнее действие.
- Неподтверждённый multi-intent результат всегда требует ручного просмотра.

## Данные и модель

Не заменяйте исходный Bitext CSV. При обновлении данных сначала создайте отдельную версию dataset/taxonomy и новую ветку эксперимента. Сохраняйте source hash, split manifest, calibration provenance и test results в паспорте модели.

Артефакты joblib являются pickle. Загружайте только локальные доверенные файлы. API и Gradio демонстрация не аутентифицируют пользователей и не предназначены для публикации в интернете без отдельной инженерной доработки.
