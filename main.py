import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

# Загружаем переменные окружения
load_dotenv()

# Список репозиториев
MODEL_LIST = [
    "unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF",
    "unsloth/Qwen3.6-27B-MTP-GGUF",
    "unsloth/gemma-4-12b-it-GGUF",
]

# Список отдельных файлов в репозиториях для скачивания
TARGET_FILES = {
    "unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF": [
        "Devstral-Small-2-24B-Instruct-2512-IQ4_XS.gguf",
    ],
    "unsloth/Qwen3.6-27B-MTP-GGUF":[
        "Qwen3.6-27B-IQ4_XS.gguf",
        "Qwen3.6-27B-Q4_K_M.gguf",
    ],
    "unsloth/gemma-4-12b-it-GGUF":[
        "gemma-4-12b-it-UD-Q6_K_XL.gguf",
        "gemma-4-12b-it-Q8_0.gguf",
        "MTP/gemma-4-12B-it-MTP-Q8_0.gguf",
    ],
}

# Директория для хранения
MODELS_DIR = Path(os.getenv("HF_MODELS_DIR", "models"))

# Токен Hugginface для ускорения скачивания и обхода ошибок 429
HF_TOKEN = os.getenv("HF_TOKEN")

# Логирование для прозрачности процесса
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

if not HF_TOKEN:
    logger.warning("Переменная окружения HF_TOKEN не найдена в .env")


def get_remote_metadata(repo_id: str, filename: str) -> dict | None:
    """Получает размер и ETag файла с HF для сравнения с локальной копией."""
    api = HfApi()
    try:
        url = hf_hub_url(repo_id=repo_id, filename=filename)
        info = api.get_hf_file_metadata(url=url, token=HF_TOKEN)
        return {"size": info.size, "etag": info.etag}
    except Exception as e:
        logger.exception(f"Не удалось получить метаданные для {repo_id}/{filename}: {e}")
        return None


def download_model(repo_id: str) -> None:
    """Скачивает модель, пропуская уже существующие идентичные файлы."""
    logger.info(f"📦 Начало обработки: {repo_id}")
    local_dir = MODELS_DIR / repo_id.replace("/", "_")
    local_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    # Получаем список всех файлов в репозитории
    target_files = TARGET_FILES.get(repo_id, [])
    try:
        remote_files = api.list_repo_files(repo_id=repo_id, token=HF_TOKEN)
        if target_files:
            remote_files = [x for x in remote_files if x in target_files]
    except Exception as e:
        logger.error(f"❌ Ошибка получения списка файлов для {repo_id}: {e}")
        return

    for filename in remote_files:
        target_path = local_dir / filename
        metadata = get_remote_metadata(repo_id, filename)

        # Проверка: файл существует И размер совпадает с удалённым
        if target_path.exists() and metadata:
            local_size = target_path.stat().st_size
            if local_size == metadata["size"]:
                logger.info(f"⏭️  Пропуск {filename} (идентичный файл уже существует)")
                continue

        # Загрузка с возможностью докачки
        logger.info(f"⬇️  Загрузка {filename}...")
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=local_dir,
            token=HF_TOKEN,
            force_download=False,
        )


def main() -> None:
    logger.info(f"🎯 Целевая директория: {MODELS_DIR.absolute()}")
    for model_id in MODEL_LIST:
        download_model(model_id)
    logger.info("✅ Все модели обработаны.")


if __name__ == "__main__":
    main()
