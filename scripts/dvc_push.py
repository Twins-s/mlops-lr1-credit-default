"""dvc push в хранилище-репозиторий GitHub (замена S3-хранилища DagsHub).

Чтение данных идёт по HTTP с raw.githubusercontent.com (remote `storage`,
записан в .dvc/config и одинаков для всех). Запись по HTTP GitHub не принимает,
поэтому push делается в два шага:

1. dvc push -r storage-push — в локальный клон репозитория-хранилища;
   путь к клону машинно-зависимый и задаётся только через --local;
2. git commit + git push клона — объекты попадают на GitHub.

    python scripts/dvc_push.py

Если клона ещё нет (свежий сеанс Colab), он создаётся рядом с проектом;
для записи нужен токен в переменных окружения GITHUB_USER / GITHUB_TOKEN.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

STORAGE_REPO = "Twins-s/mlops-dvc-storage"
REMOTE = "storage-push"


def run(*cmd: str, cwd: Path | None = None, capture: bool = False) -> str:
    result = subprocess.run(
        cmd, cwd=cwd, check=True, text=True, capture_output=capture, encoding="utf-8"
    )
    return (result.stdout or "").strip()


def storage_dir() -> Path:
    try:
        url = run("dvc", "config", f"remote.{REMOTE}.url", capture=True)
    except subprocess.CalledProcessError:
        url = ""
    if url:
        path = Path(url)
        return path if path.is_absolute() else (Path(".dvc") / path).resolve()
    path = Path("..").resolve() / "mlops-dvc-storage"
    run("dvc", "remote", "add", "--local", "-f", REMOTE, str(path))
    return path


def ensure_clone(path: Path) -> None:
    if (path / ".git").exists():
        run("git", "pull", "-q", "--rebase", cwd=path)
        return
    user, token = os.environ.get("GITHUB_USER"), os.environ.get("GITHUB_TOKEN")
    auth = f"{user}:{token}@" if user and token else ""
    run("git", "clone", "-q", f"https://{auth}github.com/{STORAGE_REPO}.git", str(path))


def main() -> None:
    path = storage_dir()
    ensure_clone(path)
    run("dvc", "push", "-r", REMOTE)
    run("git", "add", "-A", cwd=path)
    if not run("git", "status", "--porcelain", cwd=path, capture=True):
        print("хранилище актуально, новых объектов нет")
        return
    message = sys.argv[1] if len(sys.argv) > 1 else "dvc push"
    run("git", "commit", "-q", "-m", message, cwd=path)
    run("git", "push", "-q", "origin", "HEAD", cwd=path)
    print(f"объекты отправлены в https://github.com/{STORAGE_REPO}")


if __name__ == "__main__":
    main()
