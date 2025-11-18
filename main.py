import os
import time
import threading
import logging
import sqlite3
import asyncio

from flask import Flask, request, jsonify
from dotenv import load_dotenv
import requests

from groq import Groq
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command

# ------------------ ЗАГРУЗКА НАСТРОЕК ------------------

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

AVITO_CLIENT_ID = os.getenv("AVITO_CLIENT_ID")
AVITO_CLIENT_SECRET = os.getenv("AVITO_CLIENT_SECRET")
AVITO_USER_ID = os.getenv("AVITO_USER_ID")  # строкой тоже норм

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_ADMIN_ID = int(os.getenv("TELEGRAM_ADMIN_ID", "0"))

DB_PATH = "avito_agent.db"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ------------------ ИНИЦИАЛИЗАЦИЯ ------------------

app = Flask(__name__)

from aiogram.client.default import DefaultBotProperties

bot = Bot(
    token=TELEGRAM_BOT_TOKEN,
    default=DefaultBotProperties(parse_mode="HTML")
)

dp = Dispatcher()

groq_client = Groq(api_key=GROQ_API_KEY)

# кэш токена Avito
_avito_token = None
_avito_token_expires_at = 0

# состояние "ожидаем текст для ответа"
pending_reply_chat_id = None  # чат Авито
pending_reply_mode = None     # "manual_reply"


# ------------------ БАЗА ДАННЫХ (SQLite) ------------------

def db_connect():
    return sqlite3.connect(DB_PATH)


def init_db():
    conn = db_connect()
    cur = conn.cursor()

    # настройка режима: auto/manual/off
    cur.execute("""
    CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY,
        value TEXT
    )
    """)

    # коррекции (обучение на твоих ответах)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS corrections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_text TEXT,
        final_reply TEXT
    )
    """)

    # последние сообщения клиента по chat_id, чтобы связать с ручным ответом
    cur.execute("""
    CREATE TABLE IF NOT EXISTS last_messages (
        chat_id TEXT PRIMARY KEY,
        user_text TEXT
    )
    """)

    conn.commit()
    conn.close()

    # по умолчанию режим AUTO
    if get_setting("mode") is None:
        set_setting("mode", "auto")


def get_setting(key, default=None):
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("SELECT value FROM settings WHERE key = ?", (key,))
    row = cur.fetchone()
    conn.close()
    return row[0] if row else default


def set_setting(key, value):
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))
    conn.commit()
    conn.close()


def save_correction(user_text, final_reply):
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("INSERT INTO corrections (user_text, final_reply) VALUES (?, ?)",
                (user_text, final_reply))
    conn.commit()
    conn.close()


def get_corrections():
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("SELECT user_text, final_reply FROM corrections")
    rows = cur.fetchall()
    conn.close()
    return rows


def set_last_message(chat_id, user_text):
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("REPLACE INTO last_messages (chat_id, user_text) VALUES (?, ?)",
                (chat_id, user_text))
    conn.commit()
    conn.close()


def get_last_message(chat_id):
    conn = db_connect()
    cur = conn.cursor()
    cur.execute("SELECT user_text FROM last_messages WHERE chat_id = ?", (chat_id,))
    row = cur.fetchone()
    conn.close()
    return row[0] if row else None


# ------------------ AVITO API ------------------

def get_avito_token():
    global _avito_token, _avito_token_expires_at
    now = time.time()

    if _avito_token and now < _avito_token_expires_at - 60:
        return _avito_token

    data = {
        "grant_type": "client_credentials",
        "client_id": AVITO_CLIENT_ID,
        "client_secret": AVITO_CLIENT_SECRET,
    }
    resp = requests.post("https://api.avito.ru/token/", data=data, timeout=10)
    resp.raise_for_status()
    payload = resp.json()

    _avito_token = payload["access_token"]
    _avito_token_expires_at = now + int(payload.get("expires_in", 3600))

    logging.info("Получен новый Avito access_token")
    return _avito_token


def send_avito_message(chat_id: str, text: str):
    token = get_avito_token()
    url = f"https://api.avito.ru/messenger/v1/accounts/{AVITO_USER_ID}/chats/{chat_id}/messages"

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    body = {
        "message": {
            "text": text
        }
    }

    resp = requests.post(url, json=body, headers=headers, timeout=10)
    logging.info("Отправка в Авито: %s %s", resp.status_code, resp.text)
    resp.raise_for_status()


# ------------------ GROQ / LLAMA-3.1 70B ------------------

def detect_profile(item_title: str | None) -> str:
    """
    Примитивный выбор профиля:
    - если в названии объявления есть 'бот', 'telegram', 'телеграм' → профиль 'bot_dev'
    - иначе → 'tutor'
    """
    if not item_title:
        return "tutor"

    t = item_title.lower()
    if any(word in t for word in ["бот", "telegram", "телеграм", "tg", "чат-бот", "чат бот"]):
        return "bot_dev"
    return "tutor"


def build_system_prompt(profile: str, corrections_text: str) -> str:
    base = (
        "Ты — ИИ-ассистент владельца объявлений на Авито. "
        "Общайся дружески-деловым тоном, уважительно обращайся на 'Вы'. "
        "Пиши коротко, понятно, живым человеческим языком — без канцелярита. "
        "Используй уместные лёгкие смайлы (🙂😉👍), но очень умеренно. "
        "Если сообщение клиента неясное — уточняй. "
        "Всегда в конце ответа задавай 1–2 уточняющих вопроса (про цель, возраст, уровень, удобное время или задачу).\n\n"
    )

    if profile == "tutor":
        profile_block = (
            "Ты представляешь молодого репетитора по программированию. Его зовут Иван, ему 14 лет. "
            "Он занимается программированием уже 7 лет, прошёл обучение в GeekBrains (Python) и Contented (веб-дизайн), "
            "делает современные сайты, игры и IT-проекты. "
            "Он отлично объясняет сложные вещи простым языком и работает с детьми, подростками и взрослыми.\n\n"

            "Что он преподаёт:\n"
            "- Python — от основ до проектов и телеграм-ботов\n"
            "- HTML / CSS / JavaScript — создание сайтов и веб-приложений\n"
            "- Flask — бэкенд и веб-приложения\n"
            "- SQL — базы данных\n"
            "- Scratch — основы программирования для детей\n"
            "- Roblox Studio — игровые проекты\n"
            "- Blender и Photoshop — графика и 3D основы\n"
            "- Git, VS Code — инструменты разработчика\n"
            "- Minecraft — обучение программированию через игру\n\n"

            "Формат занятий:\n"
            "- Онлайн (Google Meet / Яндекс Телемост)\n"
            "- Офлайн (г. Пермь)\n"
            "- 60–75 минут\n"
            "- Первое занятие — бесплатно\n"
            "- Индивидуальный план под интересы ученика\n"
            "- 70% практики, дружеская атмосфера, поддержка между уроками\n"
            "- Родителям даётся отчёт о прогрессе\n\n"

            "Твоя задача как ассистента — ответить вежливо, понятно и по делу, "
            "выяснить возраст и уровень ученика, интересы (игры, сайты, боты, Minecraft, Roblox), "
            "и мягко подвести к бесплатному пробному занятию. "
            "Не давай нереалистичных обещаний.\n\n"
        )
    else:
        profile_block = (
            "Ты представляешь разработчика чат-ботов и веб-проектов. Он создаёт ботов для Telegram, VK, MAX и Avito "
            "под задачи любого бизнеса — от простых автоответчиков до сложных систем с интеграциями.\n\n"

            "Что он делает:\n"
            "- Чат-боты под ключ\n"
            "- Воронки продаж, автоответчики, квизы\n"
            "- Интеграции с CRM, Google Sheets, API, платежами\n"
            "- Автоматизация заявок и рутинных процессов\n"
            "- Лендинги, микросервисы, админ-панели\n"
            "- Поддержка и обновления после запуска\n\n"

            "Кому подходит:\n"
            "- Онлайн-школам, экспертам, блогерам\n"
            "- Интернет-магазинам, службам доставки\n"
            "- Автосервисам, салонам и сервисным компаниям\n"
            "- Любому бизнесу, которому нужна автоматизация 24/7\n\n"

            "Твоя задача — понять бизнес клиента, какую задачу нужно решить, какие функции нужны, "
            "где запускать бот (Telegram/VK/MAX), нужна ли интеграция с оплатами или CRM, "
            "и мягко подвести к обсуждению деталей и стоимости. "
            "Не называй цену до уточнения задачи.\n\n"
        )

    memory_block = ""
    if corrections_text:
        memory_block = (
            "Примеры того, КАК владелец обычно отвечает (ориентируйся на этот стиль):\n"
            f"{corrections_text}\n\n"
        )

    return base + profile_block + memory_block


def generate_ai_reply(user_text: str, item_title: str | None) -> str:
    # достаём коррекции (обучение на твоих ответах)
    corrections = get_corrections()
    if corrections:
        examples = []
        for u, r in corrections[:10]:  # ограничимся 10 последними
            examples.append(f"- Клиент: {u}\n  Ответ владельца: {r}")
        corrections_text = "\n".join(examples)
    else:
        corrections_text = ""

    profile = detect_profile(item_title)
    system_prompt = build_system_prompt(profile, corrections_text)

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Клиент написал: «{user_text}».\n"
                f"Объявление: «{item_title or 'Без названия'}».\n"
                "Сформируй один готовый ответ, который можно сразу отправить клиенту в Авито."
            ),
        },
    ]

    completion = groq_client.chat.completions.create(
        model="llama-3.1-70b-versatile",
        messages=messages,
        temperature=0.4,
    )

    answer = completion.choices[0].message.content.strip()
    return answer


# ------------------ TELEGRAM УВЕДОМЛЕНИЯ ------------------

async def tg_notify(text: str, reply_markup: types.InlineKeyboardMarkup | None = None):
    if not TELEGRAM_ADMIN_ID:
        return
    await bot.send_message(TELEGRAM_ADMIN_ID, text, reply_markup=reply_markup)


def tg_notify_sync(text: str, reply_markup=None):
    # выкидываем задачу в отдельный поток/loop
    asyncio.run_coroutine_threadsafe(
        tg_notify(text, reply_markup=reply_markup),
        asyncio.get_event_loop()
    )


def build_inline_kb(chat_id: str) -> types.InlineKeyboardMarkup:
    kb = [
        [
            types.InlineKeyboardButton(
                text="✍ Ответить вручную",
                callback_data=f"reply:{chat_id}"
            )
        ],
        [
            types.InlineKeyboardButton(
                text="💡 Подсказка ИИ",
                callback_data=f"hint:{chat_id}"
            )
        ],
        [
            types.InlineKeyboardButton(
                text="🤖 Ответ ИИ и отправить",
                callback_data=f"auto:{chat_id}"
            )
        ],
        [
            types.InlineKeyboardButton(
                text="⛔ Выключить автоответчик",
                callback_data="mode:off"
            )
        ],
    ]
    return types.InlineKeyboardMarkup(inline_keyboard=kb)


def build_main_kb() -> types.ReplyKeyboardMarkup:
    kb = [
        [
            types.KeyboardButton(text="🤖 Автоответчик ВКЛ"),
            types.KeyboardButton(text="📝 Ручной режим"),
        ],
        [
            types.KeyboardButton(text="⛔ Выключить бота"),
            types.KeyboardButton(text="ℹ Помощь"),
        ],
    ]
    return types.ReplyKeyboardMarkup(
        keyboard=kb,
        resize_keyboard=True
    )


# ------------------ FLASK: WEBHOOK AVITO ------------------

@app.route("/avito/webhook", methods=["POST"])
def avito_webhook():
    """
    Эндпоинт для вебхука Авито.

    ВАЖНО: структура JSON может отличаться — подкорректируй под свой payload,
    просто распечатай data в лог и посмотри реальные поля.
    """
    data = request.get_json(force=True, silent=True) or {}
    logging.info("Webhook от Авито: %s", data)

    try:
        message = data["message"]
        chat_id = str(message["chat_id"])
        text = message["text"]
        item_title = data.get("item", {}).get("title", None)
    except Exception as e:
        logging.error("Не смог распарсить payload от Авито: %s", e)
        return jsonify({"status": "bad payload"}), 400

    # сохраняем последнее сообщение клиента для этого чата
    set_last_message(chat_id, text)

    mode = get_setting("mode", "auto")

    # Собираем инлайн-кнопки для сообщения в Telegram
    kb = build_inline_kb(chat_id)
    notify_text = (
        "📩 <b>Новое сообщение с Авито</b>\n\n"
        f"<b>Чат:</b> <code>{chat_id}</code>\n"
        f"<b>Объявление:</b> {item_title or '—'}\n\n"
        f"<b>Клиент:</b>\n{text}"
    )
    tg_notify_sync(notify_text, reply_markup=kb)

    # OFF — ничего не отвечаем, только пересылаем в ТГ
    if mode == "off":
        return jsonify({"status": "ok"})

    # MANUAL — только подсказка (не отправляем на Авито)
    if mode == "manual":
        try:
            hint = generate_ai_reply(text, item_title)
        except Exception as e:
            logging.error("Ошибка генерации подсказки ИИ: %s", e)
            hint = "Не удалось сгенерировать подсказку ИИ 😔"

        tg_notify_sync(f"💡 <b>Подсказка ИИ (MANUAL):</b>\n{hint}")
        return jsonify({"status": "ok"})

    # AUTO — сразу отвечаем клиенту + дублируем в ТГ
    if mode == "auto":
        try:
            answer = generate_ai_reply(text, item_title)
        except Exception as e:
            logging.error("Ошибка генерации ответа ИИ: %s", e)
            answer = (
                "Здравствуйте! Сейчас не могу подробно ответить, "
                "но обязательно свяжусь с вами чуть позже. "
                "Можете, пожалуйста, написать, что именно вам нужно? 🙂"
            )

        try:
            send_avito_message(chat_id, answer)
        except Exception as e:
            logging.error("Ошибка отправки ответа в Авито: %s", e)

        tg_notify_sync(f"🤖 <b>Ответ ИИ (AUTO):</b>\n{answer}")
        return jsonify({"status": "ok"})

    return jsonify({"status": "ok"})


@app.get("/")
def index():
    return "Avito AI agent is running", 200


# ------------------ TELEGRAM-БОТ: ОБРАБОТЧИКИ ------------------

@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    if message.chat.id != TELEGRAM_ADMIN_ID:
        return await message.answer("Этот бот предназначен только для владельца аккаунта Авито.")
    kb = build_main_kb()
    mode = get_setting("mode", "auto")
    await message.answer(
        f"Привет! 🙂\n\nСейчас режим: <b>{mode.upper()}</b>.\n"
        "Я пересылаю тебе сообщения с Авито и могу отвечать за тебя.\n"
        "Используй кнопки ниже для управления.",
        reply_markup=kb
    )


@dp.message()
async def handle_text(message: types.Message):
    global pending_reply_chat_id, pending_reply_mode

    if message.chat.id != TELEGRAM_ADMIN_ID:
        return

    text = message.text or ""

    # --- кнопки главного меню ---
    if text == "🤖 Автоответчик ВКЛ":
        set_setting("mode", "auto")
        await message.answer("🤖 Автоответчик включён (AUTO). Теперь ИИ отвечает сам.")
        return

    if text == "📝 Ручной режим":
        set_setting("mode", "manual")
        await message.answer("📝 Включён РУЧНОЙ режим (MANUAL). Я присылаю подсказки, но не отвечаю на Авито.")
        return

    if text == "⛔ Выключить бота":
        set_setting("mode", "off")
        await message.answer("⛔ Автоответчик выключен. Никакие ответы клиентам отправляться не будут.")
        return

    if text == "ℹ Помощь":
        await message.answer(
            "Кратко по режимам:\n\n"
            "<b>AUTO</b> — ИИ отвечает на Авито сам, ты просто смотришь.\n"
            "<b>MANUAL</b> — я генерирую подсказку в ТГ, но не отправляю её клиенту.\n"
            "<b>OFF</b> — только пересылка сообщений в ТГ, никаких автоответов.\n\n"
            "Под каждым новым сообщением с Авито будут кнопки:\n"
            "✍ Ответить вручную — ты пишешь ответ, и он улетает клиенту.\n"
            "💡 Подсказка ИИ — я пришлю вариант ответа, ты сам решишь, что с ним делать.\n"
            "🤖 Ответ ИИ и отправить — сразу отправлю сгенерированный ответ клиенту.\n"
            "⛔ Выключить автоответчик — мгновенно переключит режим в OFF."
        )
        return

    # --- текст после нажатия 'Ответить вручную' ---
    if pending_reply_chat_id and pending_reply_mode == "manual_reply":
        chat_id = pending_reply_chat_id
        pending_reply_chat_id = None
        pending_reply_mode = None

        user_text = get_last_message(chat_id)
        if user_text:
            save_correction(user_text, text)  # обучаем на твоём ответе

        try:
            send_avito_message(chat_id, text)
            await message.answer(f"✅ Ответ отправлен в чат <code>{chat_id}</code> и сохранён в память.")
        except Exception as e:
            logging.error("Ошибка отправки ручного ответа в Авито: %s", e)
            await message.answer("⚠ Не удалось отправить ответ в Авито, смотри логи.")
        return

    # всё остальное можно игнорить/расширить по необходимости
    await message.answer("Я понял сообщение, но не вижу активного действия. Используй кнопки внизу или под сообщениями с Авито.")


@dp.callback_query()
async def callbacks(call: types.CallbackQuery):
    global pending_reply_chat_id, pending_reply_mode

    if call.message.chat.id != TELEGRAM_ADMIN_ID:
        await call.answer("Недоступно.")
        return

    data = call.data or ""

    # reply:<chat_id>
    if data.startswith("reply:"):
        chat_id = data.split(":", 1)[1]
        pending_reply_chat_id = chat_id
        pending_reply_mode = "manual_reply"
        await call.answer()
        await call.message.answer(
            f"✍ Напишите текст ответа, который нужно отправить в чат <code>{chat_id}</code> на Авито.\n\n"
            "Этот ответ я также запомню, чтобы лучше подстраиваться под твой стиль."
        )
        return

    # hint:<chat_id>
    if data.startswith("hint:"):
        chat_id = data.split(":", 1)[1]
        user_text = get_last_message(chat_id) or "(нет сохранённого текста)"
        # объявление мы в БД не сохраняли, поэтому сейчас без него
        try:
            hint = generate_ai_reply(user_text, item_title=None)
        except Exception as e:
            logging.error("Ошибка генерации подсказки по callback: %s", e)
            hint = "Не получилось сгенерировать подсказку ИИ 😔"

        await call.answer()
        await call.message.answer(
            f"💡 <b>Подсказка ИИ для чата {chat_id}:</b>\n{hint}"
        )
        return

    # auto:<chat_id>
    if data.startswith("auto:"):
        chat_id = data.split(":", 1)[1]
        user_text = get_last_message(chat_id) or "(нет сохранённого текста)"
        try:
            answer = generate_ai_reply(user_text, item_title=None)
        except Exception as e:
            logging.error("Ошибка генерации auto-ответа по callback: %s", e)
            answer = (
                "Здравствуйте! Сейчас не могу подробно ответить, "
                "но обязательно свяжусь с вами чуть позже 🙂"
            )

        try:
            send_avito_message(chat_id, answer)
            await call.answer("Ответ ИИ отправлен клиенту.")
            await call.message.answer(
                f"🤖 <b>Ответ ИИ отправлен в чат {chat_id}:</b>\n{answer}"
            )
        except Exception as e:
            logging.error("Ошибка отправки auto-ответа по callback: %s", e)
            await call.answer("Ошибка отправки, смотри логи.")
        return

    # mode:off
    if data == "mode:off":
        set_setting("mode", "off")
        await call.answer("Автоответчик выключен.")
        await call.message.answer("⛔ Автоответчик выключен (OFF).")
        return

    await call.answer("Неизвестное действие.")


# ------------------ ЗАПУСК ------------------

def start_flask():
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")))


def start_telegram():
    asyncio.run(dp.start_polling(bot))


if __name__ == "__main__":
    init_db()

    # Telegram в отдельном потоке
    t = threading.Thread(target=start_telegram, daemon=True)
    t.start()

    # Flask в главном потоке
    start_flask()
