from __future__ import annotations

import os
import re
import zipfile
from pathlib import Path
from urllib.parse import urlparse


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_kaggle_reference(value: str) -> tuple[str, str]:
    """Return (kind, handle) for a Kaggle URL or compact handle."""
    value = (value or "").strip().rstrip("/")
    if not value:
        raise ValueError("Chưa nhập link hoặc mã Kaggle.")
    if value.startswith(("http://", "https://")):
        parsed = urlparse(value)
        if "kaggle.com" not in parsed.netloc.lower():
            raise ValueError("Đường dẫn không thuộc kaggle.com.")
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 3 and parts[0] == "datasets":
            return "dataset", f"{parts[1]}/{parts[2]}"
        if len(parts) >= 2 and parts[0] == "competitions":
            return "competition", parts[1]
        raise ValueError("Link Kaggle phải có dạng /datasets/owner/name hoặc /competitions/name.")
    if value.startswith("competition:"):
        return "competition", value.split(":", 1)[1].strip()
    if re.fullmatch(r"[^/\s]+/[^/\s]+", value):
        return "dataset", value
    raise ValueError("Mã Dataset phải có dạng owner/dataset.")


def _extract_if_zip(path: Path) -> Path:
    if not path.is_file() or path.suffix.lower() != ".zip":
        return path
    destination = path.with_suffix("")
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / ".extract_complete"
    if not marker.exists():
        with zipfile.ZipFile(path) as archive:
            archive.extractall(destination)
        marker.touch()
    return destination


def download_kaggle(reference: str, token: str | None = None, output_dir: str | Path | None = None) -> tuple[Path, str, str]:
    """Download a Kaggle dataset/competition and return local root, kind and handle."""
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token.strip()
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("Thiếu kagglehub. Chạy: pip install --upgrade kagglehub") from exc
    kind, handle = parse_kaggle_reference(reference)
    try:
        if kind == "dataset":
            path = kagglehub.dataset_download(handle, output_dir=str(output_dir) if output_dir else None)
        else:
            downloader = getattr(kagglehub, "competition_download", None)
            if downloader is None:
                raise RuntimeError("Phiên bản kagglehub hiện tại chưa hỗ trợ competition_download. Hãy nâng cấp kagglehub.")
            path = downloader(handle, output_dir=str(output_dir) if output_dir else None)
    except Exception as exc:
        message = str(exc)
        if kind == "competition":
            message += " Hãy đăng nhập Kaggle và chấp nhận điều khoản của cuộc thi trên trang Kaggle trước."
        raise RuntimeError(f"Không tải được {kind} '{handle}': {message}") from exc
    return _extract_if_zip(Path(path)), kind, handle


def discover_image_directories(root: str | Path, maximum: int = 12) -> list[tuple[str, int]]:
    """Rank directories by number of image files directly inside them."""
    root = Path(root)
    if not root.exists():
        return []
    counts: dict[Path, int] = {}
    for current, _, files in os.walk(root):
        count = sum(Path(name).suffix.lower() in IMAGE_EXTENSIONS for name in files)
        if count:
            counts[Path(current)] = count
    ranked = sorted(counts.items(), key=lambda item: (-item[1], len(item[0].parts), str(item[0])))
    return [(str(path), count) for path, count in ranked[:maximum]]
