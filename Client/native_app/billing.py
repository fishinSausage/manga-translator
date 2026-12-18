"""Read key-scoped billing totals and allocate spend using reported token prices.

Allocations are not provider-verified per-request charges. Billing may lag, and
other use of the same API key can affect the difference from the baseline.
"""
from decimal import Decimal, InvalidOperation
import hashlib
import queue
import re
import threading
import time
from urllib.parse import quote

from .settings import redact
from .pricing import dollars, request_cost

# OpenAI's cost report runs several minutes behind usage. A smaller total than
# the batch's estimates is treated as billing still catching up, not as the price.
CAUGHT_UP_SHARE = Decimal("0.9")
# After the batch, billing is read again until it covers the estimates or stops
# changing for SETTLED_READINGS readings in a row.
SETTLE_INTERVAL_SECONDS = 120.
SETTLED_READINGS = 3
SETTLE_MAX_READINGS = 10

# The latest batch's billing state per translation key, kept while the app runs:
# (UTC day, its baseline, spend it expects billing to report since that baseline).
# Billing for a batch can arrive after the next batch has read its baseline; the
# next batch leaves that still-unbilled spend out of its own.
_EXPECTED = {}
_EXPECTED_LOCK = threading.Lock()


class BillingError(Exception):
    pass


def money(value):
    try:
        result = Decimal(str(value)) if not isinstance(value, bool) else Decimal("NaN")
    except (InvalidOperation, ValueError):
        result = Decimal("NaN")
    if not result.is_finite():
        raise BillingError("Billing returned an invalid USD amount.")
    return result


def matches_redacted_key(key, redacted):
    if not isinstance(redacted, str):
        return False
    parts = re.split(r"(?:\.{2,}|\*+|…+)", redacted)
    return (len(parts) == 2 and bool(parts[0]) and len(parts[1]) >= 3
            and key.startswith(parts[0]) and key.endswith(parts[1]))


class AdminCostsClient:
    """Only read administration endpoints, without logging response bodies/keys."""
    def __init__(self, admin_key, api_key, cancelled):
        import requests
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {admin_key}"})
        self.api_key = api_key
        self.cancelled = cancelled
        self.key_id = None
        self.deadline = 0.

    def get(self, path, params):
        if self.cancelled.is_set():
            raise BillingError("Billing check cancelled.")
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise BillingError("Billing check timed out.")
        try:
            response = self.session.get("https://api.openai.com/v1" + path, params=params,
                timeout=(min(3., remaining), min(7., remaining)), allow_redirects=False)
            try:
                if response.status_code != 200:
                    raise BillingError(f"OpenAI billing returned HTTP {response.status_code}. Check Admin key access.")
                data = response.json()
            finally:
                response.close()
        except BillingError:
            raise
        except Exception:
            raise BillingError("Could not read OpenAI billing. Check your connection and Admin key.") from None
        if self.cancelled.is_set():
            raise BillingError("Billing check cancelled.")
        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            raise BillingError("OpenAI returned an invalid billing response.")
        return data

    def listing(self, path, params=None):
        params = dict(params or {}, limit=100)
        seen = set()
        while True:
            data = self.get(path, params)
            yield from data["data"]
            if not data.get("has_more"):
                return
            cursor = data.get("last_id")
            if not isinstance(cursor, str) or not cursor or cursor in seen:
                raise BillingError("OpenAI returned invalid billing pagination.")
            seen.add(cursor)
            params["after"] = cursor

    def resolve_key(self):
        self.deadline = time.monotonic() + 20.
        matches = set()
        for project in self.listing("/organization/projects"):
            if not isinstance(project, dict) or not isinstance(project.get("id"), str):
                raise BillingError("OpenAI returned an invalid project listing.")
            path = "/organization/projects/" + quote(project["id"], safe="") + "/api_keys"
            for key in self.listing(path, {"owner_project_access": "any"}):
                if isinstance(key, dict) and matches_redacted_key(self.api_key, key.get("redacted_value")):
                    if isinstance(key.get("id"), str) and key["id"]:
                        matches.add(key["id"])
        if len(matches) != 1:
            raise BillingError("Could not uniquely identify the translation API key.")
        self.key_id = matches.pop()

    def total_since(self, start_day):
        if not self.key_id:
            raise BillingError("Translation API key has not been identified.")
        self.deadline = time.monotonic() + 15.
        # Costs are daily buckets. A partial-day end excludes today's record;
        # include the current UTC day through the next midnight boundary.
        end_day = (int(time.time()) // 86400 + 1) * 86400
        params = {"start_time": start_day, "end_time": end_day,
                  "bucket_width": "1d", "limit": 180,
                  "api_key_ids": [self.key_id], "group_by": ["api_key_id"]}
        total, seen = Decimal(0), set()
        while True:
            data = self.get("/organization/costs", params)
            for bucket in data["data"]:
                if not isinstance(bucket, dict) or not isinstance(bucket.get("results"), list):
                    raise BillingError("OpenAI returned an invalid cost bucket.")
                for result in bucket["results"]:
                    if not isinstance(result, dict) or result.get("api_key_id") != self.key_id:
                        raise BillingError("Billing could not be scoped to the translation API key.")
                    amount = result.get("amount")
                    if not isinstance(amount, dict) or amount.get("currency") != "usd":
                        raise BillingError("Billing did not provide a USD amount.")
                    total += money(amount.get("value"))
            if not data.get("has_more"):
                return total
            cursor = data.get("next_page")
            if not isinstance(cursor, str) or not cursor or cursor in seen:
                raise BillingError("OpenAI returned invalid cost pagination.")
            seen.add(cursor)
            params["page"] = cursor

    def close(self):
        self.session.close()
        self.api_key = ""
        self.session.headers.pop("Authorization", None)


class BillingTracker:
    """One daemon handles read requests; Abort and Qt never wait for its HTTP calls."""
    def __init__(self, admin_key, api_key, snapshot, publish, *, client_factory=AdminCostsClient):
        self.admin_key, self.api_key = admin_key, api_key
        self.snapshot, self.publish = snapshot, publish
        self.client_factory = client_factory
        self.cancelled = threading.Event()
        self.ready, self.finished = threading.Event(), threading.Event()
        self.requests = queue.Queue()
        self.lock = threading.Lock()
        self.successes = set()
        self.activity, self.last_trigger = 0, 0
        self.base = snapshot()
        self.seen_responses = {response for job in self.base.values() for response in job.get("responses", ())}
        self.start_day = int(time.time()) // 86400 * 86400
        self.baseline = None
        self.missing_pricing = False
        self.key_fingerprint = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
        self.last_delta = Decimal(0)
        self.billed_final = None

    def start(self):
        threading.Thread(target=self.run, name="Native billing", daemon=True).start()

    def emit(self, message, **data):
        if not self.cancelled.is_set():
            try:
                self.publish(dict(kind="billing", message=redact(message, (self.api_key, self.admin_key)), **data))
            except RuntimeError:
                # The window may already have closed while an HTTP read drained.
                self.close()

    def observe(self, event):
        kind = event.get("kind")
        if kind not in {"usage", "finished", "batch_error"}:
            return
        with self.lock:
            if kind == "usage":
                response_id = event.get("payload", {}).get("response_id")
                if response_id:
                    if response_id in self.seen_responses:
                        return
                    self.seen_responses.add(response_id)
            if kind == "finished" and event.get("status") == "complete" and event.get("page_id") in self.successes:
                return
            self.activity += 1
            if kind == "usage" and request_cost(event.get("payload", {})) is None:
                self.missing_pricing = True
            if kind == "finished" and event.get("status") == "complete":
                page_id = event.get("page_id")
                self.successes.add(page_id)
                if len(self.successes) % 5 == 0:
                    self.last_trigger = self.activity
                    self.requests.put("check")

    def finish(self):
        with self.lock:
            # Include the final pages and reported spend on failed pages, and wait
            # for billing to catch up with checks made during the batch.
            if self.activity:
                self.requests.put("settle")
            self.requests.put(None)

    def close(self):
        self.cancelled.set()
        self.requests.put(None)
        self.record_expected()

    def new_spend(self):
        """Each page's estimated spend since the batch started, for pages with any."""
        jobs = self.snapshot()
        weights = {page_id: money(job["cost_usd"]) - money(self.base[page_id]["cost_usd"])
                   for page_id, job in jobs.items() if page_id in self.base}
        return {page_id: weight for page_id, weight in weights.items() if weight > 0}

    def record_expected(self):
        if self.baseline is None:
            return
        try:
            estimated = sum(self.new_spend().values(), Decimal(0))
        except Exception:
            return
        # Billing that stopped changing is final; otherwise expect the larger of the
        # estimate and what billing already shows.
        expected = self.billed_final if self.billed_final is not None else max(estimated, self.last_delta)
        with _EXPECTED_LOCK:
            _EXPECTED[self.key_fingerprint] = (self.start_day, self.baseline, expected)

    def unbilled_earlier_spend(self, total):
        """Spend of the previous batch with this key that billing has not reported by total."""
        with _EXPECTED_LOCK:
            earlier = _EXPECTED.get(self.key_fingerprint)
        if earlier is None or earlier[0] != self.start_day:
            return Decimal(0)  # Another UTC day's billing is outside today's total.
        _day, baseline, expected = earlier
        return max(Decimal(0), expected - (total - baseline))

    def check(self, total, *, settled=False, waiting=""):
        """Allocate billed spend; return False while billing is still catching up.

        settled: billing has stopped changing after the batch, so allocate whatever it reports.
        """
        checked = time.time()
        weights = self.new_spend()
        if self.missing_pricing:
            self.emit("Billing checked; incomplete token pricing prevents allocation. Estimates kept.", checked_at=checked)
            return True
        delta = total - self.baseline
        self.last_delta = max(self.last_delta, delta)
        if not weights:
            self.emit("Billing checked; no priced requests to allocate.", checked_at=checked)
            return True
        if delta < 0:
            self.emit("Billing total decreased; previous values kept.", checked_at=checked)
            return True
        estimated = sum(weights.values())
        if delta == 0 and settled:
            self.billed_final = delta
            self.emit("Billing has not reported this batch's spend; estimates kept.", checked_at=checked)
            return True
        if delta < estimated * CAUGHT_UP_SHARE and not settled:
            self.emit(f"OpenAI billing so far shows {dollars(float(delta))} of about "
                      f"{dollars(float(estimated))} estimated. It runs a few minutes behind, "
                      f"so estimates are kept until it catches up{waiting}.", checked_at=checked)
            return False
        if settled:
            self.billed_final = delta
        # Recompute the cumulative allocation each time: delayed earlier spend
        # must not be assigned entirely to the next five completed pages.
        weight_sum, assigned, allocations = sum(weights.values()), Decimal(0), {}
        for index, (page_id, weight) in enumerate(weights.items()):
            share = delta - assigned if index == len(weights) - 1 else delta * weight / weight_sum
            assigned += share
            base = self.base[page_id]
            allocations[page_id] = dict(amount=float(money(base["allocated_cost_usd"]) + share),
                covered_estimate=float(money(base["allocated_estimate_usd"]) + weight), checked_at=checked)
        self.emit("Billing updated · costs allocated by token-price weights.",
                  allocations=allocations, checked_at=checked)
        return True

    def settle(self, client):
        readings = []
        while len(readings) < SETTLE_MAX_READINGS:
            readings.append(money(client.total_since(self.start_day)))
            settled = len(readings) >= SETTLED_READINGS and len(set(readings[-SETTLED_READINGS:])) == 1
            if self.check(readings[-1], settled=settled, waiting="; checking again in 2 minutes"):
                return
            if self.cancelled.wait(SETTLE_INTERVAL_SECONDS):
                return
        self.emit("Billing was still changing after the batch; estimates kept.", checked_at=time.time())

    def run(self):
        client = None
        try:
            try:
                client = self.client_factory(self.admin_key, self.api_key, self.cancelled)
                client.resolve_key()
                total = money(client.total_since(self.start_day))
                unbilled = self.unbilled_earlier_spend(total)
                self.baseline = total + unbilled
                self.emit("Billing baseline recorded; page estimates update at the next check."
                          + (f" {dollars(float(unbilled))} of an earlier batch's spend that billing has not"
                             " reported yet is left out." if unbilled else ""))
            except Exception as exc:
                self.emit(f"Billing unavailable: {exc} Estimates kept.")
            finally:
                self.ready.set()
            while not self.cancelled.is_set():
                task = self.requests.get()
                if task is None:
                    return
                if self.baseline is not None:
                    self.emit("Checking billing… Page estimates remain available.")
                    try:
                        if task == "settle":
                            self.settle(client)
                        else:
                            self.check(money(client.total_since(self.start_day)))
                    except Exception as exc:
                        self.emit(f"Billing unavailable: {exc} Previous values kept.")
        finally:
            self.record_expected()
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
            self.admin_key = self.api_key = ""
            self.finished.set()
