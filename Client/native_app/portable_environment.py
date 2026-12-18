"""Keep caches and model operations local in the standalone native edition."""
import os
from pathlib import Path


def configure_portable_environment(root):
    root = Path(root).resolve()
    if not (root / "portable-native.json").is_file():
        return False
    cache = root / "output/cache"
    for name, folder in {"HF_HOME": "huggingface", "TORCH_HOME": "torch",
                         "XDG_CACHE_HOME": "", "ULTRALYTICS_CONFIG_DIR": "ultralytics",
                         "MPLCONFIGDIR": "matplotlib"}.items():
        os.environ[name] = str(cache / folder)
    # All model weights are bundled. OpenAI requests remain independent of
    # these model-library flags; detector analytics and auto-install are disabled.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    return True
