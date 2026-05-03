import argparse
import json
import os
import sys

import anthropic
import requests
from dotenv import load_dotenv
import mlx_whisper

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
YOUTRACK_TOKEN = os.getenv("YOUTRACK_TOKEN")
YOUTRACK_URL = os.getenv("YOUTRACK_URL")

PROJECTS = {
    "ops": {"id": "OPS", "name": "Оперативные задачи"},
    "b2b": {"id": "B2B", "name": "Б2Б портал"},
    "mob": {"id": "MOB", "name": "Мобильное приложение"},
    "wms": {"id": "WMS", "name": "WMS"},
    "qr": {"id": "QR", "name": "QR ценники"},
    "pim": {"id": "PIM", "name": "PIM система"},
    "price": {"id": "PRICE", "name": "Ценообразование"},
}

TEAM = [
    "Иванов (1С разработчик)",
    "Петров (1С разработчик)",
    "Сидоров (тестировщик/аналитик/тех.поддержка)",
    "Козлов (PHP разработчик)",
]

SYSTEM_PROMPT = """Ты — ассистент руководителя отдела разработки IT-компании, которая занимается торговлей сантехникой.
Команда: 2 разработчика 1С, 1 тестировщик/аналитик/тех.поддержка (все 1С), 1 PHP разработчик (Б2Б портал).
Проекты: Б2Б портал, Мобильное приложение, WMS, QR ценники, PIM система, Ценообразование.
Оперативные задачи (OPS) — короткие задачи: баги, мелкие доработки, вопросы поддержки.

Твоя задача — разобрать транскрипт встречи и вернуть ТОЛЬКО валидный JSON, без пояснений и markdown.

Формат ответа:
{
  "create": [
    {
      "title": "Короткое название задачи",
      "description": "Подробное описание что нужно сделать",
      "project": "shortName проекта (OPS/B2B/MOB/WMS/QR/PIM/PRICE)",
      "assignee": "Имя исполнителя или null",
      "priority": "Normal/Major/Critical"
    }
  ],
  "update": [
    {
      "title": "Название существующей задачи из контекста",
      "changes": "Что именно изменилось или добавилось",
      "youtrack_id": "ID задачи если упомянут, иначе null"
    }
  ],
  "ambiguous": [
    "Фрагмент из транскрипта где говорится о задаче но непонятно новая это или существующая"
  ]
}

Правила:
- Если задача явно новая — в create
- Если упоминается существующая задача и понятно какая — в update  
- Если непонятно новая или существующая — в ambiguous
- Игнорируй общие обсуждения без конкретных действий
- title должен быть конкретным и actionable, не более 80 символов
"""


def transcribe(audio_path: str) -> str:
    print(f"🎙  Транскрибирую {audio_path}...")
    result = mlx_whisper.transcribe(
        audio_path,
        path_or_hf_repo="mlx-community/whisper-large-v3-mlx"
    )
    transcript = result["text"]
    # Сохраняем транскрипт рядом со скриптом
    transcript_path = audio_path.rsplit(".", 1)[0] + "_transcript.txt"
    with open(transcript_path, "w") as f:
        f.write(transcript)
    print(f"✅ Транскрипт сохранён: {transcript_path}")
    return transcript


def fetch_open_tasks() -> str:
    """Подтягиваем открытые задачи из YouTrack для контекста."""
    headers = {
        "Authorization": f"Bearer {YOUTRACK_TOKEN}",
        "Content-Type": "application/json",
    }
    params = {
        "query": "State: {In Progress},{Open},{To Do} updated: -30d",
        "fields": "id,summary,project(shortName),assignee(name)",
        "top": 150,
    }
    try:
        resp = requests.get(
            f"{YOUTRACK_URL}/api/issues",
            headers=headers,
            params=params,
            timeout=10,
        )
        resp.raise_for_status()
        issues = resp.json()
        if not issues:
            return "Открытых задач не найдено."
        lines = []
        for issue in issues:
            assignee = issue.get("assignee", {})
            assignee_name = assignee.get("name", "—") if assignee else "—"
            lines.append(
                f"[{issue['id']}] {issue['summary']} "
                f"(проект: {issue['project']['shortName']}, исполнитель: {assignee_name})"
            )
        return "\n".join(lines)
    except Exception as e:
        print(f"⚠️  Не удалось загрузить задачи из YouTrack: {e}")
        return "Не удалось загрузить существующие задачи."


def extract_tasks(transcript: str, meeting_type: str) -> dict:
    print("🤖 Отправляю транскрипт в Claude...")
    open_tasks = fetch_open_tasks()

    user_message = f"""Тип встречи: {"Оперативная (вторник)" if meeting_type == "ops" else "Стратегическая (среда)"}

Существующие открытые задачи в YouTrack:
{open_tasks}

Транскрипт встречи:
{transcript}
"""
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=2000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    raw = response.content[0].text.strip()
    # Убираем markdown-обёртку если вдруг есть
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]

    return json.loads(raw)


def print_tasks(tasks: dict):
    create = tasks.get("create", [])
    update = tasks.get("update", [])
    ambiguous = tasks.get("ambiguous", [])

    print("\n" + "=" * 60)
    print(f"📋 НОВЫЕ ЗАДАЧИ ({len(create)})")
    print("=" * 60)
    for i, t in enumerate(create, 1):
        print(f"\n[{i}] {t['title']}")
        print(f"    Проект:     {t['project']}")
        print(f"    Приоритет:  {t['priority']}")
        print(f"    Исполнитель:{t.get('assignee') or '—'}")
        print(f"    Описание:   {t['description'][:120]}...")

    if update:
        print(f"\n{'=' * 60}")
        print(f"🔄 ОБНОВЛЕНИЯ СУЩЕСТВУЮЩИХ ЗАДАЧ ({len(update)})")
        print("=" * 60)
        for i, t in enumerate(update, 1):
            print(f"\n[{i}] {t['title']}")
            print(f"    ID:       {t.get('youtrack_id') or 'не определён'}")
            print(f"    Изменения:{t['changes']}")

    if ambiguous:
        print(f"\n{'=' * 60}")
        print(f"❓ НЕОДНОЗНАЧНЫЕ — требуют ручной проверки ({len(ambiguous)})")
        print("=" * 60)
        for i, fragment in enumerate(ambiguous, 1):
            print(f"\n[{i}] {fragment}")


def confirm() -> bool:
    print("\n" + "=" * 60)
    answer = input("Создать задачи в YouTrack? [y/N]: ").strip().lower()
    return answer == "y"


def create_in_youtrack(tasks: dict):
    headers = {
        "Authorization": f"Bearer {YOUTRACK_TOKEN}",
        "Content-Type": "application/json",
    }
    created = 0
    for t in tasks.get("create", []):
        payload = {
            "summary": t["title"],
            "description": t.get("description", ""),
            "project": {"id": get_project_id(t["project"])},
        }
        try:
            resp = requests.post(
                f"{YOUTRACK_URL}/api/issues",
                headers=headers,
                json=payload,
                timeout=10,
            )
            resp.raise_for_status()
            issue = resp.json()
            print(f"✅ Создана: [{issue.get('idReadable', '?')}] {t['title']}")
            created += 1
        except Exception as e:
            print(f"❌ Ошибка при создании '{t['title']}': {e}")

    print(f"\n🎉 Создано задач: {created}/{len(tasks.get('create', []))}")


def get_project_id(short_name: str) -> str:
    """Получаем внутренний ID проекта по shortName."""
    headers = {"Authorization": f"Bearer {YOUTRACK_TOKEN}"}
    resp = requests.get(
        f"{YOUTRACK_URL}/api/admin/projects",
        headers=headers,
        params={"fields": "id,shortName"},
        timeout=10,
    )
    resp.raise_for_status()
    for p in resp.json():
        if p["shortName"] == short_name:
            return p["id"]
    raise ValueError(f"Проект {short_name} не найден в YouTrack")


def main():
    parser = argparse.ArgumentParser(description="Meeting → YouTrack tasks")
    parser.add_argument("audio", help="Путь к аудиофайлу встречи")
    parser.add_argument(
        "--type",
        choices=["ops", "strat"],
        required=True,
        help="Тип встречи: ops (вторник) или strat (среда)",
    )
    parser.add_argument(
        "--transcript",
        help="Использовать готовый транскрипт вместо аудио (пропустить Whisper)",
    )
    args = parser.parse_args()

    # Транскрипция
    if args.transcript:
        with open(args.transcript) as f:
            transcript = f.read()
        print(f"📄 Загружен транскрипт: {args.transcript}")
    else:
        transcript = transcribe(args.audio)

    # Извлечение задач через Claude
    tasks = extract_tasks(transcript, args.type)

    # Показываем что нашли
    print_tasks(tasks)

    # Подтверждение и создание
    if tasks.get("create"):
        if confirm():
            create_in_youtrack(tasks)
        else:
            print("Отменено. Задачи не созданы.")
    else:
        print("\nНовых задач для создания не найдено.")


if __name__ == "__main__":
    main()
