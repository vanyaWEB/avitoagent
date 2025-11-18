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
AVITO_USER_ID = os.getenv("AVITO_USER_ID")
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

tg_loop = None  # event loop телеграм-бота

# кэш токена Avito
_avito_token = None
_avito_token_expires_at = 0

pending_reply_chat_id = None
pending_reply_mode = None


# ------------------ БАЗА ДАННЫХ ------------------

def db_connect():
    return sqlite3.connect(DB_PATH)


def init_db():
    conn = db_connect()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY,
        value TEXT
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS corrections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_text TEXT,
        final_reply TEXT
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS last_messages (
        chat_id TEXT PRIMARY KEY,
        user_text TEXT
    )
    """)

    conn.commit()
    conn.close()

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

    logging.info("Получен новый токен Avito")
    return _avito_token


def send_avito_message(chat_id: str, text: str):
    token = get_avito_token()
    url = f"https://api.avito.ru/messenger/v1/accounts/{AVITO_USER_ID}/chats/{chat_id}/messages"

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    body = {"message": {"text": text}}

    resp = requests.post(url, json=body, headers=headers, timeout=10)
    logging.info("Отправка в Авито: %s %s", resp.status_code, resp.text)
    resp.raise_for_status()


# ------------------ GROQ ------------------

def detect_profile(item_title: str | None) -> str:
    if not item_title:
        return "tutor"
    t = item_title.lower()
    if any(w in t for w in ["бот", "telegram", "телеграм", "tg"]):
        return "bot_dev"
    return "tutor"


def build_system_prompt(profile: str, corrections_text: str) -> str:
    base = ( "Ты — ИИ-ассистент владельца объявлений на Авито. " "Общайся дружески-деловым тоном, уважительно обращайся на 'Вы'. " "Пиши коротко, понятно, живым человеческим языком — без канцелярита. " "Используй уместные лёгкие смайлы (🙂😉👍), но очень умеренно. " "Если сообщение клиента неясное — уточняй. " "Всегда в конце ответа задавай 1–2 уточняющих вопроса (про цель, возраст, уровень, удобное время или задачу).\n\n" )

    if profile == "tutor":
        prof = ( "Ты представляешь молодого репетитора по программированию. Его зовут Иван, ему 14 лет. " "Он занимается программированием уже 7 лет, прошёл обучение в GeekBrains (Python) и Contented (веб-дизайн), " "делает современные сайты, игры и IT-проекты. " "Он отлично объясняет сложные вещи простым языком и работает с детьми, подростками и взрослыми.\n\n" "Что он преподаёт:\n" "- Python — от основ до проектов и телеграм-ботов\n" "- HTML / CSS / JavaScript — создание сайтов и веб-приложений\n" "- Flask — бэкенд и веб-приложения\n" "- SQL — базы данных\n" "- Scratch — основы программирования для детей\n" "- Roblox Studio — игровые проекты\n" "- Blender и Photoshop — графика и 3D основы\n" "- Git, VS Code — инструменты разработчика\n" "- Minecraft — обучение программированию через игру\n\n" "Формат занятий:\n" "- Онлайн (Google Meet / Яндекс Телемост)\n" "- Офлайн (г. Пермь)\n" "- 60–75 минут\n" "- Первое занятие — бесплатно\n" "- Индивидуальный план под интересы ученика\n" "- 70% практики, дружеская атмосфера, поддержка между уроками\n" "- Родителям даётся отчёт о прогрессе\n\n" "Твоя задача как ассистента — ответить вежливо, понятно и по делу, " "выяснить возраст и уровень ученика, интересы (игры, сайты, боты, Minecraft, Roblox), " "и мягко подвести к бесплатному пробному занятию. " "Не давай нереалистичных обещаний.\n\n" )
    else:
        prof = ( "Ты представляешь разработчика чат-ботов и веб-проектов. Он создаёт ботов для Telegram, VK, MAX и Avito " "под задачи любого бизнеса — от простых автоответчиков до сложных систем с интеграциями.\n\n" "Что он делает:\n" "- Чат-боты под ключ\n" "- Воронки продаж, автоответчики, квизы\n" "- Интеграции с CRM, Google Sheets, API, платежами\n" "- Автоматизация заявок и рутинных процессов\n" "- Лендинги, микросервисы, админ-панели\n" "- Поддержка и обновления после запуска\n\n" "Кому подходит:\n" "- Онлайн-школам, экспертам, блогерам\n" "- Интернет-магазинам, службам доставки\n" "- Автосервисам, салонам и сервисным компаниям\n" "- Любому бизнесу, которому нужна автоматизация 24/7\n\n" "Твоя задача — понять бизнес клиента, какую задачу нужно решить, какие функции нужны, " "где запускать бот (Telegram/VK/MAX), нужна ли интеграция с оплатами или CRM, " "и мягко подвести к обсуждению деталей и стоимости. " "Не называй цену до уточнения задачи.\n\n" )

    mem = f"Примеры стиля:\n{corrections_text}\n\n" if corrections_text else ""

    return base + prof + mem


def generate_ai_reply(user_text: str, item_title: str | None) -> str:
    corrections = get_corrections()
    if corrections:
        examples = "\n".join(
            f"- Клиент: {u}\n  Ответ: {r}"
            for u, r in corrections[-10:]
        )
    else:
        examples = ""

    prompt = build_system_prompt(detect_profile(item_title), examples)

    completion = groq_client.chat.completions.create(
        model="llama-3.1-70b-versatile",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user",
             "content": f"Клиент написал: {user_text}. Ответь одним сообщением."}
        ],
        temperature=0.4,
    )

    return completion.choices[0].message.content.strip()


# ------------------ TELEGRAM ------------------

async def tg_notify(text: str, reply_markup: types.InlineKeyboardMarkup | None = None):
    if TELEGRAM_ADMIN_ID:
        await bot.send_message(TELEGRAM_ADMIN_ID, text, reply_markup=reply_markup)


def tg_notify_sync(text: str, reply_markup=None):
    global tg_loop
    if tg_loop is None:
        logging.warning("tg_loop ещё не готов — уведомление пропущено")
        return

    asyncio.run_coroutine_threadsafe(
        tg_notify(text, reply_markup),
        tg_loop
    )


# ------------------ КНОПКИ ------------------

def build_inline_kb(chat_id: str):
    return types.InlineKeyboardMarkup(
        inline_keyboard=[
            [types.InlineKeyboardButton("✍ Ответить вручную", callback_data=f"reply:{chat_id}")],
            [types.InlineKeyboardButton("💡 Подсказка ИИ", callback_data=f"hint:{chat_id}")],
            [types.InlineKeyboardButton("🤖 Автоответ", callback_data=f"auto:{chat_id}")],
            [types.InlineKeyboardButton("⛔ Выключить автоответчик", callback_data="mode:off")],
        ]
    )


def build_main_kb():
    return types.ReplyKeyboardMarkup(
        keyboard=[
            [types.KeyboardButton("🤖 Автоответчик ВКЛ"), types.KeyboardButton("📝 Ручной режим")],
            [types.KeyboardButton("⛔ Выключить бота"), types.KeyboardButton("ℹ Помощь")],
        ],
        resize_keyboard=True
    )


# ------------------ ВЕБХУК AVITO ------------------

@app.route("/avito/webhook", methods=["POST"])
def avito_webhook():
    data = request.get_json(force=True, silent=True) or {}
    logging.info("Avito webhook: %s", data)

    try:
        msg = data["message"]
        chat_id = str(msg["chat_id"])
        text = msg["text"]
        item_title = data.get("item", {}).get("title")
    except:
        return jsonify({"status": "bad payload"}), 400

    set_last_message(chat_id, text)

    kb = build_inline_kb(chat_id)

    tg_notify_sync(
        f"📩 Новое сообщение с Авито\n"
        f"<b>Чат:</b> {chat_id}\n"
        f"<b>Объявление:</b> {item_title or '—'}\n\n"
        f"<b>Клиент:</b> {text}",
        reply_markup=kb
    )

    mode = get_setting("mode", "auto")

    if mode == "off":
        return jsonify({"status": "ok"})

    if mode == "manual":
        hint = generate_ai_reply(text, item_title)
        tg_notify_sync(f"💡 Подсказка ИИ:\n{hint}")
        return jsonify({"status": "ok"})

    if mode == "auto":
        answer = generate_ai_reply(text, item_title)
        send_avito_message(chat_id, answer)
        tg_notify_sync(f"🤖 Автоответ:\n{answer}")
        return jsonify({"status": "ok"})

    return jsonify({"status": "ok"})


@app.get("/")
def index():
    return "Avito Agent Running", 200


# ------------------ TELEGRAM БОТ ------------------

@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    if message.chat.id != TELEGRAM_ADMIN_ID:
        return await message.answer("Нет доступа.")
    mode = get_setting("mode", "auto")
    await message.answer(
        f"Привет! Режим: <b>{mode}</b>.",
        reply_markup=build_main_kb()
    )


@dp.message()
async def handle_text(message: types.Message):
    global pending_reply_chat_id, pending_reply_mode

    if message.chat.id != TELEGRAM_ADMIN_ID:
        return

    txt = message.text

    if txt == "🤖 Автоответчик ВКЛ":
        set_setting("mode", "auto")
        return await message.answer("Автоответ включён.")

    if txt == "📝 Ручной режим":
        set_setting("mode", "manual")
        return await message.answer("Ручной режим включён.")

    if txt == "⛔ Выключить бота":
        set_setting("mode", "off")
        return await message.answer("Бот выключен.")

    if txt == "ℹ Помощь":
        return await message.answer("AUTO / MANUAL / OFF")

    if pending_reply_chat_id:
        chat_id = pending_reply_chat_id
        pending_reply_chat_id = None
        pending_reply_mode = None

        original = get_last_message(chat_id)
        if original:
            save_correction(original, txt)

        send_avito_message(chat_id, txt)
        return await message.answer("Ответ отправлен клиенту.")

    await message.answer("Используй кнопки.")


@dp.callback_query()
async def callbacks(call: types.CallbackQuery):
    global pending_reply_chat_id, pending_reply_mode

    data = call.data

    if data.startswith("reply:"):
        chat_id = data.split(":")[1]
        pending_reply_chat_id = chat_id
        pending_reply_mode = "manual_reply"
        await call.answer()
        return await call.message.answer(f"Введите текст ответа для чата {chat_id}")

    if data.startswith("hint:"):
        chat_id = data.split(":")[1]
        msg = get_last_message(chat_id)
        hint = generate_ai_reply(msg, None)
        await call.answer()
        return await call.message.answer(f"Подсказка:\n{hint}")

    if data.startswith("auto:"):
        chat_id = data.split(":")[1]
        msg = get_last_message(chat_id)
        ans = generate_ai_reply(msg, None)
        send_avito_message(chat_id, ans)
        await call.answer("Отправлено!")
        return await call.message.answer(f"Автоответ:\n{ans}")

    if data == "mode:off":
        set_setting("mode", "off")
        await call.answer("Отключено.")
        return await call.message.answer("Автоответчик выключен.")

    await call.answer("???")


# ------------------ ЗАПУСК ------------------

def start_flask():
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")))


def start_telegram():
    global tg_loop
    tg_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(tg_loop)
    tg_loop.run_until_complete(dp.start_polling(bot, handle_signals=False))


if __name__ == "__main__":
    init_db()

    t = threading.Thread(target=start_telegram, daemon=True)
    t.start()

    start_flask()
