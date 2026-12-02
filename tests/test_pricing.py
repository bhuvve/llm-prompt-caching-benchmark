import pytest

from prompt_cache_bench.pricing import Pricing, pricing_for
from prompt_cache_bench.types import CallResult

P = Pricing(input=4.0, output=20.0, cache_write=5.0, cache_read=0.2)


def result(**kw) -> CallResult:
    base = dict(text="", uncached_input=0, cache_write=0, cache_read=0, output=0)
    base.update(kw)
    return CallResult(**base)


def test_cache_write_costs_more_than_base():
    r = result(uncached_input=26, cache_write=10_000, output=100)
    assert P.cost(r) == pytest.approx((26 * 4 + 10_000 * 5 + 100 * 20) / 1e6)
    assert P.cost(r) > P.cost_without_cache(r)


def test_cache_read_is_discounted():
    r = result(uncached_input=30, cache_read=10_000, output=100)
    assert P.cost(r) == pytest.approx((30 * 4 + 10_000 * 0.2 + 100 * 20) / 1e6)
    assert P.cost_without_cache(r) == pytest.approx((10_030 * 4 + 100 * 20) / 1e6)


def test_response_cache_hit_is_free():
    r = result(uncached_input=10_000, output=100, from_response_cache=True)
    assert P.cost(r) == 0.0


def test_mistral_has_no_cache_discount():
    p = pricing_for("mistral.mistral-large-3-675b-instruct")
    r = result(uncached_input=60, cache_read=7_936, output=50)
    assert p.cost(r) == pytest.approx(p.cost_without_cache(r))


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="No pricing"):
        pricing_for("not-a-model")
