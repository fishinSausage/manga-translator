"""Billing runs minutes behind usage: partial totals must not replace page estimates."""
from decimal import Decimal
import unittest
from unittest.mock import patch

from native_app import billing
from native_app.billing import BillingTracker


class FakeClient:
    def __init__(self, totals):
        self.totals = list(totals)

    def total_since(self, _start_day):
        return self.totals.pop(0) if len(self.totals) > 1 else self.totals[0]


def tracker(costs):
    """Two pages that cost nothing at the baseline and the given estimates now."""
    jobs = {"000001": dict(cost_usd=0., allocated_cost_usd=0., allocated_estimate_usd=0., responses=())}
    jobs["000002"] = dict(jobs["000001"])
    events = []
    result = BillingTracker("admin", "key", lambda: {key: dict(job) for key, job in jobs.items()}, events.append)
    for page_id, cost in zip(jobs, costs):
        jobs[page_id] = dict(jobs[page_id], cost_usd=cost)
    result.baseline = Decimal("1.00")
    return result, events


class BillingLagTests(unittest.TestCase):
    def setUp(self):
        billing._EXPECTED.clear()

    def test_a_partial_total_keeps_the_estimates(self):
        result, events = tracker([.3, .1])
        self.assertFalse(result.check(Decimal("1.11")))
        self.assertNotIn("allocations", events[-1])
        self.assertIn("$0.1100 of about $0.4000", events[-1]["message"])

    def test_a_caught_up_total_is_allocated_by_estimate(self):
        result, events = tracker([.3, .1])
        self.assertTrue(result.check(Decimal("1.38")))
        allocations = events[-1]["allocations"]
        self.assertAlmostEqual(allocations["000001"]["amount"], .285)
        self.assertAlmostEqual(allocations["000002"]["amount"], .095)

    def test_after_the_batch_billing_is_read_until_it_catches_up(self):
        result, events = tracker([.3, .1])
        with patch.object(billing, "SETTLE_INTERVAL_SECONDS", 0):
            result.settle(FakeClient([Decimal("1.05"), Decimal("1.30"), Decimal("1.40")]))
        self.assertEqual(sum("allocations" in event for event in events), 1)
        self.assertAlmostEqual(events[-1]["allocations"]["000001"]["amount"], .3)

    def test_a_total_that_stops_changing_below_the_estimates_is_allocated(self):
        # A lower real price (not lag) would otherwise keep the estimates forever.
        result, events = tracker([.3, .1])
        with patch.object(billing, "SETTLE_INTERVAL_SECONDS", 0):
            result.settle(FakeClient([Decimal("1.10"), Decimal("1.20"), Decimal("1.20"), Decimal("1.20")]))
        self.assertAlmostEqual(events[-1]["allocations"]["000001"]["amount"], .15)
        self.assertEqual(sum("allocations" in event for event in events), 1)

    def test_billing_that_keeps_changing_gives_up_with_estimates(self):
        result, events = tracker([.3, .1])
        totals = [Decimal("1.00") + Decimal("0.01") * step for step in range(20)]
        with patch.object(billing, "SETTLE_INTERVAL_SECONDS", 0):
            result.settle(FakeClient(totals))
        self.assertFalse(any("allocations" in event for event in events))
        self.assertIn("still changing", events[-1]["message"])

    def test_closing_stops_the_wait_after_the_batch(self):
        result, events = tracker([.3, .1])
        result.close()
        result.cancelled.clear()  # Messages are dropped once cancelled; only the wait should end.
        with patch.object(result.cancelled, "wait", return_value=True):
            result.settle(FakeClient([Decimal("1.05")]))
        self.assertEqual(len(events), 1)

    def test_finishing_settles_even_right_after_a_regular_check(self):
        result, _events = tracker([.3, .1])
        result.activity = result.last_trigger = 5
        result.finish()
        self.assertEqual([result.requests.get_nowait(), result.requests.get_nowait()], ["settle", None])


class Client(FakeClient):
    """Fake admin client for a whole tracker run: key lookup plus billing totals."""
    def __init__(self, totals):
        super().__init__(totals)

    def resolve_key(self):
        pass

    def close(self):
        pass


def started(costs, totals):
    """A tracker whose run read its baseline from the first of totals, then stopped."""
    events = []
    jobs = {"000001": dict(cost_usd=0., allocated_cost_usd=0., allocated_estimate_usd=0., responses=())}
    result = BillingTracker("admin", "key", lambda: {key: dict(job) for key, job in jobs.items()}, events.append,
                            client_factory=lambda *_args: Client(totals))
    result.requests.put(None)
    result.run()
    jobs["000001"] = dict(jobs["000001"], cost_usd=costs)
    return result, events


class EarlierBatchTests(unittest.TestCase):
    def setUp(self):
        billing._EXPECTED.clear()

    def test_unbilled_spend_of_a_stopped_batch_is_left_out_of_the_next(self):
        first, _events = started(.45, [Decimal("10.00")])
        first.close()  # Stopped with $0.45 estimated and nothing billed yet.
        # The next batch starts once $0.15 of it has been billed.
        second, events = started(0., [Decimal("10.15")])
        self.assertEqual(second.baseline, Decimal("10.45"))
        self.assertIn("$0.3000 of an earlier batch's spend", events[0]["message"])

    def test_billing_that_already_caught_up_changes_nothing(self):
        first, _events = started(.45, [Decimal("10.00")])
        first.close()
        second, events = started(0., [Decimal("10.50")])
        self.assertEqual(second.baseline, Decimal("10.50"))
        self.assertNotIn("earlier batch", events[0]["message"])

    def test_settled_billing_below_the_estimate_is_final(self):
        # A lower real price is not still-unbilled spend for the next batch.
        first, _events = started(.45, [Decimal("10.00")])
        first.check(Decimal("10.30"), settled=True)
        first.close()
        second, _events = started(0., [Decimal("10.30")])
        self.assertEqual(second.baseline, Decimal("10.30"))

    def test_another_key_or_day_is_not_affected(self):
        first, _events = started(.45, [Decimal("10.00")])
        first.close()
        other = BillingTracker("admin", "other key", lambda: {}, lambda _event: None)
        self.assertEqual(other.unbilled_earlier_spend(Decimal("10.00")), 0)
        later = BillingTracker("admin", "key", lambda: {}, lambda _event: None)
        later.start_day += 86400
        self.assertEqual(later.unbilled_earlier_spend(Decimal("10.00")), 0)


if __name__ == "__main__":
    unittest.main()
