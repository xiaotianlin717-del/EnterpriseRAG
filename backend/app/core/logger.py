
import logging
import os


def setup_logging():
    """初始化项目日志系统"""

    log_level = os.getenv("LOG_LEVEL", "INFO").upper()

    logging.basicConfig(
        level=log_level,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def get_logger(name: str):
    """获取项目日志记录器"""

    return logging.getLogger(f"enterprise_rag.{name}")
