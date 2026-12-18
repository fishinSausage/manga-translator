"""Standard Responses API USD estimates from reported usage, never text length.

Rates per million tokens verified 2026-10-11 against the corresponding official
model pages: https://developers.openai.com/api/docs/models/<model> .
The desktop app sends normal synchronous Responses requests; its parallel queue
is not the discounted OpenAI Batch API. Persist computed amounts with each job
so a later catalog update never reprices completed requests.
"""
import re

PRICING_DATE = "2026-10-11"
PRICING_URL = "https://developers.openai.com/api/docs/pricing"

# Input, cached input, output. None means no cached-input discount.
RATES = {
    "gpt-5.5": (5., .50, 30.),
    "gpt-5.4": (2.50, .25, 15.),
    "gpt-5.4-mini": (.75, .075, 4.50),
    "gpt-5.4-nano": (.20, .02, 1.25),
    "gpt-5.3-chat-latest": (1.75, .175, 14.),
    "gpt-5.2": (1.75, .175, 14.),
    "gpt-5.2-chat-latest": (1.75, .175, 14.),
    "gpt-5.1": (1.25, .125, 10.),
    "gpt-5.1-chat-latest": (1.25, .125, 10.),
    "gpt-5": (1.25, .125, 10.),
    "gpt-5-mini": (.25, .025, 2.),
    "gpt-5-nano": (.05, .005, .40),
    "gpt-5-chat-latest": (1.25, .125, 10.),
    "gpt-4.1": (2., .50, 8.),
    "gpt-4.1-mini": (.40, .10, 1.60),
    "gpt-4.1-nano": (.10, .025, .40),
    "gpt-4o": (2.50, 1.25, 10.),
    "gpt-4o-mini": (.15, .075, .60),
    "o4-mini": (1.10, .275, 4.40),
    "o3": (2., .50, 8.),
    "o1": (15., 7.50, 60.),
    "gpt-5.5-pro": (30., None, 180.),
    "gpt-5.4-pro": (30., None, 180.),
    "gpt-5.2-pro": (21., None, 168.),
    "gpt-5-pro": (15., None, 120.),
    "o3-pro": (20., None, 80.),
    "o1-pro": (150., None, 600.),
}
LONG_CONTEXT_MODELS = {"gpt-5.5", "gpt-5.4", "gpt-5.4-pro"}


def token_count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def usage_counts(usage):
    if not isinstance(usage, dict):
        return None, None, None
    details = usage.get("input_tokens_details")
    cached = token_count(details.get("cached_tokens")) if isinstance(details, dict) else None
    return token_count(usage.get("input_tokens")), token_count(usage.get("output_tokens")), cached


def request_cost(payload):
    """Return USD or None when a model, tier or usage breakdown is unknown."""
    model = payload.get("model")
    if not isinstance(model, str) or payload.get("service_tier") not in (None, "", "default", "auto"):
        return None
    # This early snapshot has different pricing; never assign current 4o rates.
    model = model.lower().strip()
    if model == "gpt-4o-2024-05-13":
        return None
    family = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model)
    rates = RATES.get(family)
    if rates is None:
        return None
    inputs, outputs, cached = usage_counts(payload.get("usage"))
    if inputs is None or outputs is None:
        return None
    input_rate, cache_rate, output_rate = rates
    if cache_rate is None:
        cache_rate = input_rate
        cached = 0 if cached is None else cached
    if cached is None or cached > inputs:
        return None
    total = payload["usage"].get("total_tokens")
    if total is not None and token_count(total) != inputs + outputs:
        return None
    if family in LONG_CONTEXT_MODELS and inputs > 272_000:
        input_rate, cache_rate, output_rate = input_rate * 2, cache_rate * 2, output_rate * 1.5
    # Reasoning tokens are already included in reported output_tokens.
    return ((inputs - cached) * input_rate + cached * cache_rate + outputs * output_rate) / 1_000_000


def dollars(value):
    if value is None:
        return "—"
    if 0 < value < .0001:
        return "<$0.0001"
    return f"${value:,.4f}"
