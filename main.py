import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from tqdm import tqdm

# 1. Загружаем переменные окружения
load_dotenv()

# 2. Константа со списком моделей
MODEL_LIST = [
    "bg-digitalservices/Gemma-4-26B-A4B-it-NVFP4",
    "RedHatAI/gemma-4-26B-A4B-it-NVFP4",
    # Добавьте нужные репозитории
]

# 3. Директория для хранения (по умолчанию ./models или из .env)
MODELS_DIR = Path(os.getenv("HF_MODELS_DIR", "models"))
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
    try:
        remote_files = api.list_repo_files(repo_id=repo_id, token=HF_TOKEN)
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
