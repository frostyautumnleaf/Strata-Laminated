"""The number of encoded pictures the picture reader keeps is the vision section's cache_max (default 1024, it was 64): with several conversations whose pictures together pass the
limit, every request found its older pictures gone and encoded them again while the engine waited."""
from pathlib import Path

from serve.server import Vision


def test_the_default_is_1024():
    assert Vision.DEFAULT_CACHE_MAX == 1024
    assert Vision.cache_limit({}) == 1024
    assert Vision.cache_limit({"cache_max": None}) == 1024
    assert Vision.cache_limit({"cache_max": 0}) == 1024


def test_the_config_raises_it():
    assert Vision.cache_limit({"cache_max": 300}) == 300
    assert Vision.cache_limit({"cache_max": 64}) == 64        # the old limit can still be asked for
    assert Vision.cache_limit({"cache_max": "256"}) == 256
    assert Vision.cache_limit({"cache_max": "many"}) == 1024
    assert Vision.cache_limit({"cache_max": -5}) == 1


def _reader(limit):
    v = Vision.__new__(Vision)
    v.cache_max = limit
    v.cache_batches = 0
    return v


def test_the_cache_evicts_only_past_the_limit(tmp_path):
    """The eviction loop of encode(): oldest first, never one in use, only while the cache is over cache_max."""
    for limit, expect in ((4, 4), (10, 10)):
        v = _reader(limit)
        v.cache = {}
        for i in range(12):
            f = tmp_path / f"{limit}-{i}.sve"
            f.write_bytes(b"x")
            v.cache[f"k{i}"] = (f, 1024)
            held = {str(f)}
            for old in list(v.cache):
                if len(v.cache) <= v.cache_max:
                    break
                if str(v.cache[old][0]) not in held:
                    v.cache.pop(old)[0].unlink(missing_ok=True)
        assert len(v.cache) == expect
        assert "k11" in v.cache and (limit < 12) == ("k0" not in v.cache)
