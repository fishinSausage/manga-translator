"""Minimal native preferences; API keys are encrypted with Windows DPAPI."""
import base64
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
PREFERENCES = APP / "output" / "native-app" / "settings.json"
DEFAULTS = dict(api_key="", admin_api_key="", model="", source_language="Japanese", target_language="Korean",
                overlay_without_inpainting=False, reasoning_effort="low", recommender="bipn",
                panel_mode="translate", enlarge_scale=1.75, enlarge_toned=True, enlarge_outside=False)
LANGUAGES = ("Japanese", "Korean", "English", "Chinese (Simplified)", "Chinese (Traditional)",
             "French", "German", "Spanish", "Portuguese", "Italian", "Russian", "Vietnamese",
             "Thai", "Indonesian", "Arabic")


REASONING_EFFORTS = ("low", "medium")
# Models the catalog server can use for the Recommendations shelf. The normal library always uses
# BIPN; "recommender" saves the model picked in demo mode.
RECOMMENDERS = ("lightgcn", "bipn")
# The batch panel's last mode: translate, or only enlarge bubble lettering by enlarge_scale,
# with enlarge_toned for white-edged lettering on screentone too.
PANEL_MODES = ("translate", "enlarge")


def enlarge_scale(value):
    """A saved enlarge factor, or None when it is not a usable one."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 1 < value <= 10:
        return float(value)
    return None
# (label, model, reasoning effort), cheapest first. Per-page ranges (25th–75th
# percentile) from overlay batches with a manga glossary, December 2026: mini low
# about 5,500 input and 1,900 output tokens; mini medium about 5,600 input and
# 12,000 output tokens, nearly all reasoning; GPT-5.4 low (26 pages) about 6,900
# input and 3,000 output tokens. GPT-5.4 medium is not measured yet: its range prices
# the GPT-5.4 low input and the mini medium output (10,000–14,500 tokens) at GPT-5.4 rates.
MODEL_PRESETS = (
    ("Cheapest · ≈ $0.009–0.017/page · GPT-5.4 mini (low)", "gpt-5.4-mini-2026-03-17", "low"),
    ("Mid-price · ≈ $0.04–0.07/page · GPT-5.4 (low)", "gpt-5.4-2026-03-05", "low"),
    ("Most expensive · ≈ $0.17–0.24/page · GPT-5.4 (medium)", "gpt-5.4-2026-03-05", "medium"),
)


def model_presets(model="", effort="low"):
    """The fixed presets, plus a saved choice that is not one of them so it is never lost."""
    presets = list(MODEL_PRESETS)
    if model and (model, effort) not in [(preset[1], preset[2]) for preset in presets]:
        presets.append((model if effort == "low" else f"{model} · {effort} reasoning", model, effort))
    return presets


class DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _dpapi(data, decrypt=False):
    if os.name != "nt":
        raise OSError("Remembered API keys require Windows DPAPI.")
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    buffer = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source, result = DataBlob(len(data), buffer), DataBlob()
    fn = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    fn.argtypes = [ctypes.POINTER(DataBlob), ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(DataBlob)]
    fn.restype = wintypes.BOOL
    if not fn(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise OSError("Windows could not unlock the saved credential." if decrypt else
                      "Windows could not protect the credential.")
    try:
        return ctypes.string_at(result.pbData, result.cbData)
    finally:
        kernel.LocalFree(result.pbData)


def load_preferences(path=PREFERENCES):
    values = dict(DEFAULTS)
    values["api_key"] = os.environ.get("OPENAI_API_KEY", "")
    values["admin_api_key"] = os.environ.get("OPENAI_ADMIN_KEY", "")
    if Path(path).exists():
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("Expected native settings object")
            for key in ("model", "source_language", "target_language"):
                if isinstance(raw.get(key), str):
                    values[key] = raw[key]
            for key in ("source_language", "target_language"):
                if values[key] not in LANGUAGES:
                    values[key] = DEFAULTS[key]
            if raw.get("reasoning_effort") in REASONING_EFFORTS:
                values["reasoning_effort"] = raw["reasoning_effort"]
            if raw.get("recommender") in RECOMMENDERS:
                values["recommender"] = raw["recommender"]
            if raw.get("panel_mode") in PANEL_MODES:
                values["panel_mode"] = raw["panel_mode"]
            if enlarge_scale(raw.get("enlarge_scale")):
                values["enlarge_scale"] = enlarge_scale(raw["enlarge_scale"])
            if isinstance(raw.get("enlarge_toned"), bool):
                values["enlarge_toned"] = raw["enlarge_toned"]
            if isinstance(raw.get("enlarge_outside"), bool):
                values["enlarge_outside"] = raw["enlarge_outside"]
            if isinstance(raw.get("overlay_without_inpainting"), bool):
                values["overlay_without_inpainting"] = raw["overlay_without_inpainting"]
            notices = []
            for key, stored, title in (("api_key", "protected_key", "API key"),
                                       ("admin_api_key", "protected_admin_key", "Admin key")):
                if stored not in raw:
                    continue
                try:
                    values[key] = (_dpapi(base64.b64decode(raw[stored], validate=True), True).decode("utf-8")
                                   if raw[stored] else "")
                except (ValueError, OSError, TypeError, UnicodeError):
                    values[key] = ""
                    notices.append(f"Saved {title} could not be unlocked. Enter it again.")
            if notices:
                values["credential_notice"] = " ".join(notices)
        except (ValueError, OSError, TypeError):
            values["credential_notice"] = "Saved settings could not be fully loaded. Enter your API key again."
    return values


def save_preferences(values, path=PREFERENCES):
    raw = {key: values[key] for key in ("model", "source_language", "target_language")}
    raw["reasoning_effort"] = (values.get("reasoning_effort") if values.get("reasoning_effort") in REASONING_EFFORTS
                               else DEFAULTS["reasoning_effort"])
    raw["overlay_without_inpainting"] = values.get("overlay_without_inpainting") is True
    raw["recommender"] = (values.get("recommender") if values.get("recommender") in RECOMMENDERS
                          else DEFAULTS["recommender"])
    raw["panel_mode"] = values.get("panel_mode") if values.get("panel_mode") in PANEL_MODES else DEFAULTS["panel_mode"]
    raw["enlarge_scale"] = enlarge_scale(values.get("enlarge_scale")) or DEFAULTS["enlarge_scale"]
    raw["enlarge_toned"] = values.get("enlarge_toned") is not False
    raw["enlarge_outside"] = values.get("enlarge_outside") is True
    raw["protected_key"] = base64.b64encode(_dpapi(values["api_key"].encode("utf-8"))).decode("ascii")
    admin_key = values.get("admin_api_key", "")
    raw["protected_admin_key"] = (base64.b64encode(_dpapi(admin_key.encode("utf-8"))).decode("ascii")
                                  if admin_key else "")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def credential_values(values):
    return tuple(values.get(key, "") for key in ("api_key", "admin_api_key")
                 if isinstance(values.get(key), str) and values[key])


def redact(text, api_key):
    secrets = (api_key,) if isinstance(api_key, str) else api_key if isinstance(api_key, (tuple, list)) else ()
    result = str(text)
    for secret in sorted({key for key in secrets if isinstance(key, str) and key}, key=len, reverse=True):
        result = result.replace(secret, "[redacted]")
    return result
