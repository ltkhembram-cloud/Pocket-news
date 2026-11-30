import asyncio
import inspect
import logging
import os
import re
import shutil
from pathlib import Path

from pypdf import PdfReader
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

import llm_agent
import pdf_engine

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

BASE_TMP_DIR = Path("/tmp/tg_pdf_bot")
BASE_TMP_DIR.mkdir(parents=True, exist_ok=True)

TEXTS = {
    "en": {
        "welcome": (
            "✅ Language set to **English**.\n\n"
            "Send me multiple **PDFs** to merge them with **100% lossless quality**, "
            "or send high-res **images (as Documents/Files)** to convert them into a **100% lossless PDF**.\n\n"
            "💡 *Tip:* You can also type instructions like *\"Put Chapter 1 first and name it Physics_Notes.pdf\"* before or instead of clicking Merge."
        ),
        "photo_warning": (
            "⚠️ You sent a compressed **Photo**. Telegram reduces image quality when sent as a regular photo.\n\n"
            "For **100% lossless quality**, please send images as **File / Document** (tap 📎 -> File)."
        ),
        "unsupported_file": (
            "❌ Unsupported file format. Please send **PDF** files or uncompressed **JPEG / PNG** images as Documents."
        ),
        "queued_status": (
            "📥 **File Added:** `{filename}`\n\n"
            "📚 **Current Queue:**\n"
            "• PDFs: **{pdf_count}**\n"
            "• Images: **{img_count}**\n\n"
            "Send more files, type custom ordering/filename instructions, or choose an action below:"
        ),
        "btn_merge": "📄 Merge PDFs",
        "btn_img2pdf": "🖼️ Images to PDF",
        "btn_clear": "🗑️ Clear Queue",
        "cleared": "🗑️ Queue cleared and all temporary files have been deleted.",
        "need_two_pdfs": "⚠️ Please upload at least **2 PDF files** before merging.",
        "need_one_image": "⚠️ Please upload at least **1 image (as Document)** before converting to PDF.",
        "processing_merge": "⚙️ Analyzing content with Qwen AI & merging PDFs with 100% lossless quality...",
        "processing_images": "⚙️ Converting images into a 100% lossless PDF...",
        "merge_caption": (
            "✅ **Lossless PDF Merge Complete!**\n"
            "📄 **File:** `{filename}`\n"
            "📑 **Pages:** {pages} ({count} files) | **Size:** {size_kb:.1f} KB\n\n"
            "🧠 **AI Summary:**\n{summary}"
        ),
        "img_caption": (
            "✅ **Lossless Image-to-PDF Complete!**\n"
            "📄 **File:** `{filename}`\n"
            "🖼️ **Pages:** {pages} ({count} images) | **Size:** {size_kb:.1f} KB\n\n"
            "{note}"
        ),
        "no_files_for_text": (
            "📭 Your queue is currently empty. Please send **PDFs** or **Images (as Documents)** first, or use /start to switch language."
        ),
        "error_generic": "❌ An error occurred while processing your files: `{error}`",
    },
    "bn": {
        "welcome": (
            "✅ ভাষা **বাংলা** সেট করা হয়েছে।\n\n"
            "আমাকে একাধিক **PDF ফাইল** পাঠান, আমি **১০০% লসলেস (অরিজিনাল) কোয়ালিটিতে** মার্জ করে দেব; "
            "অথবা হাই-রেজোলিউশন **ছবি (Document/File হিসেবে)** পাঠান, আমি সেগুলোকে **১০০% লসলেস PDF**-এ রূপান্তর করে দেব।\n\n"
            "💡 *টিপস:* ফাইল পাঠানোর পর আপনি চাইলে লিখেও নির্দেশ দিতে পারেন—যেমন: *\"Chapter 1 আগে রাখো এবং নাম দাও History_Notes.pdf\"*।"
        ),
        "photo_warning": (
            "⚠️ আপনি ছবিটি সাধারণ **Photo** হিসেবে পাঠিয়েছেন, যাতে টেলিগ্রাম কোয়ালিটি কমিয়ে দেয়।\n\n"
            "**১০০% অরিজিনাল (লসলেস) কোয়ালিটির** জন্য ছবিগুলো **File / Document** হিসেবে পাঠান (📎 আইকনে ক্লিক করে File সিলেক্ট করুন)।"
        ),
        "unsupported_file": (
            "❌ এই ফাইল ফরম্যাটটি সাপোর্টেড নয়। অনুগ্রহ করে **PDF** অথবা আনকম্প্রেসড **JPEG / PNG** ছবি Document হিসেবে পাঠান।"
        ),
        "queued_status": (
            "📥 **ফাইল যুক্ত হয়েছে:** `{filename}`\n\n"
            "📚 **বর্তমান তালিকা (Queue):**\n"
            "• PDF ফাইল: **{pdf_count}টি**\n"
            "• ছবি (Image): **{img_count}টি**\n\n"
            "আরও ফাইল পাঠান, কাস্টম নাম/ক্রমের নির্দেশ লিখুন, অথবা নিচের বাটন চাপুন:"
        ),
        "btn_merge": "📄 PDF মার্জ করুন",
        "btn_img2pdf": "🖼️ ছবি থেকে PDF",
        "btn_clear": "🗑️ তালিকা মুছুন",
        "cleared": "🗑️ তালিকা খালি করা হয়েছে এবং সব টেম্পোরারি ফাইল মুছে ফেলা হয়েছে।",
        "need_two_pdfs": "⚠️ মার্জ করার জন্য কমপক্ষে **২টি PDF ফাইল** আপলোড করুন।",
        "need_one_image": "⚠️ PDF বানানোর জন্য কমপক্ষে **১টি ছবি (Document হিসেবে)** আপলোড করুন।",
        "processing_merge": "⚙️ Qwen AI দিয়ে ফাইল বিশ্লেষণ ও ১০০% লসলেস কোয়ালিটিতে মার্জ করা হচ্ছে...",
        "processing_images": "⚙️ ছবিগুলোকে ১০০% লসলেস PDF-এ রূপান্তর করা হচ্ছে...",
        "merge_caption": (
            "✅ **১০০% লসলেস PDF মার্জ সম্পন্ন হয়েছে!**\n"
            "📄 **ফাইল:** `{filename}`\n"
            "📑 **মোট পৃষ্ঠা:** {pages} ({count}টি ফাইল) | **সাইজ:** {size_kb:.1f} KB\n\n"
            "🧠 **AI সারাংশ:**\n{summary}"
        ),
        "img_caption": (
            "✅ **১০০% লসলেস ছবি থেকে PDF সম্পন্ন হয়েছে!**\n"
            "📄 **ফাইল:** `{filename}`\n"
            "🖼️ **মোট পৃষ্ঠা:** {pages} ({count}টি ছবি) | **সাইজ:** {size_kb:.1f} KB\n\n"
            "{note}"
        ),
        "no_files_for_text": (
            "📭 আপনার তালিকায় কোনো ফাইল নেই। প্রথমে **PDF** বা **ছবি (Document হিসেবে)** পাঠান, অথবা ভাষা বদলাতে /start চাপুন।"
        ),
        "error_generic": "❌ ফাইল প্রসেস করার সময় একটি সমস্যা হয়েছে: `{error}`",
    },
}


def get_lang(context: ContextTypes.DEFAULT_TYPE) -> str:
    return context.user_data.get("lang", "bn")


def t(context: ContextTypes.DEFAULT_TYPE, key: str, **kwargs) -> str:
    lang = get_lang(context)
    template = TEXTS.get(lang, TEXTS["bn"]).get(key, key)
    return template.format(**kwargs) if kwargs else template


def get_user_dir(user_id: int) -> Path:
    user_dir = BASE_TMP_DIR / str(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)
    return user_dir


def clear_user_session(user_id: int, user_data: dict) -> None:
    user_data["pdfs"] = []
    user_data["images"] = []
    user_dir = BASE_TMP_DIR / str(user_id)
    if user_dir.exists():
        shutil.rmtree(user_dir, ignore_errors=True)


def get_unique_filepath(directory: Path, original_name: str) -> Path:
    safe_name = Path(original_name).name or "file"
    candidate = directory / safe_name
    stem = candidate.stem
    suffix = candidate.suffix
    counter = 1
    while candidate.exists():
        candidate = directory / f"{stem}_{counter}{suffix}"
        counter += 1
    return candidate


def sanitize_pdf_filename(filename: str, fallback: str = "merged_lossless.pdf") -> str:
    cleaned = re.sub(r'[\\/*?:"<>|\r\n]+', "_", (filename or "").strip())
    if not cleaned:
        cleaned = fallback
    if not cleaned.lower().endswith(".pdf"):
        cleaned += ".pdf"
    return cleaned


def get_pdf_page_count(pdf_path: str) -> int:
    try:
        return len(PdfReader(pdf_path).pages)
    except Exception:
        return 0


def build_action_keyboard(context: ContextTypes.DEFAULT_TYPE) -> InlineKeyboardMarkup:
    keyboard = [
        [
            InlineKeyboardButton(t(context, "btn_merge"), callback_data="action_merge"),
            InlineKeyboardButton(t(context, "btn_img2pdf"), callback_data="action_img2pdf"),
        ],
        [
            InlineKeyboardButton(t(context, "btn_clear"), callback_data="action_clear"),
        ],
    ]
    return InlineKeyboardMarkup(keyboard)


def invoke_llm_merge(
    files_metadata: list[dict],
    user_instruction: str,
    lang: str,
) -> dict:
    sig = inspect.signature(llm_agent.analyze_and_recommend_merge)
    kwargs = {
        "files_metadata": files_metadata,
        "user_instruction": user_instruction,
        "lang": lang,
    }
    if "custom_filename" in sig.parameters:
        kwargs["custom_filename"] = None
    return llm_agent.analyze_and_recommend_merge(**kwargs)


def invoke_llm_images(
    original_filenames: list[str],
    user_instruction: str,
    lang: str,
) -> dict:
    sig = inspect.signature(llm_agent.suggest_image_pdf_name)
    kwargs = {
        "original_filenames": original_filenames,
        "user_instruction": user_instruction,
        "lang": lang,
    }
    if "custom_filename" in sig.parameters:
        kwargs["custom_filename"] = None
    return llm_agent.suggest_image_pdf_name(**kwargs)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_user:
        clear_user_session(update.effective_user.id, context.user_data)

    keyboard = [
        [
            InlineKeyboardButton("বাংলা (Bengali)", callback_data="lang_bn"),
            InlineKeyboardButton("English", callback_data="lang_en"),
        ]
    ]
    prompt_text = (
        "🌐 অনুগ্রহ করে আপনার ভাষা নির্বাচন করুন:\n"
        "Please select your preferred language:"
    )
    if update.message:
        await update.message.reply_text(
            prompt_text,
            reply_markup=InlineKeyboardMarkup(keyboard),
        )


async def language_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query:
        return
    await query.answer()

    selected = "bn" if query.data == "lang_bn" else "en"
    context.user_data["lang"] = selected
    context.user_data.setdefault("pdfs", [])
    context.user_data.setdefault("images", [])

    await query.edit_message_text(
        text=t(context, "welcome"),
        parse_mode="Markdown",
    )


async def handle_compressed_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message:
        await update.message.reply_text(
            t(context, "photo_warning"),
            parse_mode="Markdown",
        )


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    user = update.effective_user
    if not message or not message.document or not user:
        return

    doc = doc_obj = message.document
    mime = (doc_obj.mime_type or "").lower()
    orig_name = doc_obj.file_name or "uploaded_file"
    ext = Path(orig_name).suffix.lower()

    is_pdf = mime == "application/pdf" or ext == ".pdf"
    is_image = mime in {"image/jpeg", "image/png"} or ext in {".jpg", ".jpeg", ".png"}

    if not (is_pdf or is_image):
        await message.reply_text(t(context, "unsupported_file"), parse_mode="Markdown")
        return

    context.user_data.setdefault("pdfs", [])
    context.user_data.setdefault("images", [])

    user_dir = get_user_dir(user.id)
    dest_path = get_unique_filepath(user_dir, orig_name)

    tg_file = await doc.get_file()
    await tg_file.download_to_drive(custom_path=str(dest_path))

    entry = {"path": str(dest_path), "filename": dest_path.name}
    if is_pdf:
        context.user_data["pdfs"].append(entry)
    else:
        context.user_data["images"].append(entry)

    pdf_count = len(context.user_data["pdfs"])
    img_count = len(context.user_data["images"])

    await message.reply_text(
        t(
            context,
            "queued_status",
            filename=dest_path.name,
            pdf_count=pdf_count,
            img_count=img_count,
        ),
        reply_markup=build_action_keyboard(context),
        parse_mode="Markdown",
    )


async def execute_merge(
    chat_id: int,
    user_id: int,
    context: ContextTypes.DEFAULT_TYPE,
    user_instruction: str = "",
) -> None:
    pdfs: list[dict] = context.user_data.get("pdfs", [])
    if len(pdfs) < 2:
        await context.bot.send_message(
            chat_id=chat_id,
            text=t(context, "need_two_pdfs"),
            parse_mode="Markdown",
        )
        return

    lang = get_lang(context)
    status_msg = await context.bot.send_message(
        chat_id=chat_id,
        text=t(context, "processing_merge"),
    )
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.UPLOAD_DOCUMENT)

    try:
        files_metadata = []
        path_lookup = {}
        for item in pdfs:
            fpath = item["path"]
            fname = item["filename"]
            path_lookup[fname] = fpath
            preview = pdf_engine.extract_preview_text(fpath, max_pages=2)
            pages = get_pdf_page_count(fpath)
            files_metadata.append(
                {
                    "filename": fname,
                    "preview_text": preview,
                    "page_count": pages,
                }
            )

        plan = await asyncio.to_thread(
            invoke_llm_merge,
            files_metadata,
            user_instruction,
            lang,
        )

        ordered_names = (
            plan.get("ordered_filenames")
            or plan.get("ordered_files")
            or plan.get("correct_order")
            or [item["filename"] for item in pdfs]
        )

        ordered_paths = []
        valid_ordered_names = []
        seen = set()
        for name in ordered_names:
            if name in path_lookup and name not in seen:
                ordered_paths.append(path_lookup[name])
                valid_ordered_names.append(name)
                seen.add(name)

        # Ensure any remaining queued PDFs omitted by the LLM are still preserved
        for item in pdfs:
            if item["filename"] not in seen:
                ordered_paths.append(item["path"])
                valid_ordered_names.append(item["filename"])
                seen.add(item["filename"])

        raw_bookmarks = plan.get("bookmark_titles") or plan.get("bookmarks")
        if isinstance(raw_bookmarks, list) and len(raw_bookmarks) == len(ordered_paths):
            custom_bookmarks = [str(b) for b in raw_bookmarks]
        else:
            custom_bookmarks = [Path(n).stem for n in valid_ordered_names]

        out_filename = sanitize_pdf_filename(
            plan.get("suggested_filename") or plan.get("filename") or "merged_lossless.pdf",
            fallback="merged_lossless.pdf",
        )
        user_dir = get_user_dir(user_id)
        output_path = user_dir / out_filename

        merge_stats = await asyncio.to_thread(
            pdf_engine.merge_pdfs_lossless,
            ordered_paths,
            str(output_path),
            custom_bookmarks,
        )

        summary = plan.get("summary") or (
            "১০টি বা একাধিক অধ্যায় একত্রে লসলেসভাবে মার্জ করা হয়েছে।"
            if lang == "bn"
            else "Files merged with 100% lossless quality."
        )
        total_pages = merge_stats.get("total_pages", 0)
        file_count = merge_stats.get("file_count", len(ordered_paths))
        size_kb = merge_stats.get("size_kb", round(output_path.stat().st_size / 1024, 2))

        caption = t(
            context,
            "merge_caption",
            filename=out_filename,
            pages=total_pages,
            count=file_count,
            size_kb=size_kb,
            summary=summary,
        )

        with open(output_path, "rb") as doc_file:
            await context.bot.send_document(
                chat_id=chat_id,
                document=doc_file,
                filename=out_filename,
                caption=caption[:1024],
                parse_mode="Markdown",
            )

        await status_msg.delete()

    except Exception as exc:
        logger.exception("Error during PDF merge")
        await status_msg.edit_text(
            t(context, "error_generic", error=str(exc)),
            parse_mode="Markdown",
        )
    finally:
        clear_user_session(user_id, context.user_data)


async def execute_images_to_pdf(
    chat_id: int,
    user_id: int,
    context: ContextTypes.DEFAULT_TYPE,
    user_instruction: str = "",
) -> None:
    images: list[dict] = context.user_data.get("images", [])
    if not images:
        await context.bot.send_message(
            chat_id=chat_id,
            text=t(context, "need_one_image"),
            parse_mode="Markdown",
        )
        return

    lang = get_lang(context)
    status_msg = await context.bot.send_message(
        chat_id=chat_id,
        text=t(context, "processing_images"),
    )
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.UPLOAD_DOCUMENT)

    try:
        orig_names = [item["filename"] for item in images]
        image_paths = [item["path"] for item in images]

        suggestion = await asyncio.to_thread(
            invoke_llm_images,
            orig_names,
            user_instruction,
            lang,
        )

        out_filename = sanitize_pdf_filename(
            suggestion.get("suggested_filename")
            or suggestion.get("filename")
            or "images_lossless.pdf",
            fallback="images_lossless.pdf",
        )
        user_dir = get_user_dir(user_id)
        output_path = user_dir / out_filename

        img_stats = await asyncio.to_thread(
            pdf_engine.images_to_pdf_lossless,
            image_paths,
            str(output_path),
        )

        note = (
            suggestion.get("message")
            or suggestion.get("confirmation_message")
            or (
                "মূল রেজোলিউশন অপরিবর্তিত রেখে PDF তৈরি করা হয়েছে।"
                if lang == "bn"
                else "Converted with 100% original resolution intact."
            )
        )
        total_pages = img_stats.get("total_pages", len(image_paths))
        image_count = img_stats.get("image_count", len(image_paths))
        size_kb = img_stats.get("size_kb", round(output_path.stat().st_size / 1024, 2))

        caption = t(
            context,
            "img_caption",
            filename=out_filename,
            pages=total_pages,
            count=image_count,
            size_kb=size_kb,
            note=note,
        )

        with open(output_path, "rb") as doc_file:
            await context.bot.send_document(
                chat_id=chat_id,
                document=doc_file,
                filename=out_filename,
                caption=caption[:1024],
                parse_mode="Markdown",
            )

        await status_msg.delete()

    except Exception as exc:
        logger.exception("Error during Image-to-PDF conversion")
        await status_msg.edit_text(
            t(context, "error_generic", error=str(exc)),
            parse_mode="Markdown",
        )
    finally:
        clear_user_session(user_id, context.user_data)


async def action_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    user = update.effective_user
    if not query or not user or not query.message:
        return

    await query.answer()
    chat_id = query.message.chat_id
    action = query.data

    if action == "action_clear":
        clear_user_session(user.id, context.user_data)
        await query.edit_message_text(t(context, "cleared"))
    elif action == "action_merge":
        await execute_merge(chat_id, user.id, context)
    elif action == "action_img2pdf":
        await execute_images_to_pdf(chat_id, user.id, context)


async def handle_text_instruction(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    user = update.effective_user
    if not message or not message.text or not user:
        return

    instruction = message.text.strip()
    pdfs = context.user_data.get("pdfs", [])
    images = context.user_data.get("images", [])

    if not pdfs and not images:
        await message.reply_text(t(context, "no_files_for_text"), parse_mode="Markdown")
        return

    lower_inst = instruction.lower()
    if images and (not pdfs or any(k in lower_inst for k in ("image", "img", "photo", "ছবি", "ইমেজ"))):
        await execute_images_to_pdf(message.chat_id, user.id, context, user_instruction=instruction)
    else:
        await execute_merge(message.chat_id, user.id, context, user_instruction=instruction)


def main() -> None:
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not bot_token:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN environment variable.")

    if not os.environ.get("GROQ_API_KEY"):
        logger.warning("GROQ_API_KEY is not set; llm_agent will rely on fallback defaults.")

    # Gracefully support running inside Google Colab / Jupyter active event loops
    try:
        loop = asyncio.get_running_loop()
        if loop.is_running():
            import nest_asyncio

            nest_asyncio.apply()
    except RuntimeError:
        pass

    application = Application.builder().token(bot_token).build()

    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CallbackQueryHandler(language_callback, pattern=r"^lang_(bn|en)$"))
    application.add_handler(CallbackQueryHandler(action_callback, pattern=r"^action_(merge|img2pdf|clear)$"))
    application.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    application.add_handler(MessageHandler(filters.PHOTO, handle_compressed_photo))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text_instruction))

    logger.info("Starting Lossless PDF & Image Telegram Bot via polling...")
    application.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
