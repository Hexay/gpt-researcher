"""An empty answer that hit the output limit is billed, so it must not be requested again unchanged (#2251)."""
from types import SimpleNamespace

import pytest

from gpt_researcher.utils import llm

CUT_OFF = ("", {"finish_reason": "length"})
EMPTY = ("", {"finish_reason": "stop"})
ANSWER = ("answer", {"finish_reason": "stop"})


@pytest.fixture
def complete(monkeypatch):
    """Runs a completion against scripted (text, metadata) replies and records what was requested."""
    monkeypatch.delenv("LLM_KWARGS", raising=False)
    seen = SimpleNamespace(limits=[], costs=[], sleeps=[])

    async def sleep(seconds):
        seen.sleeps.append(seconds)

    monkeypatch.setattr(llm.asyncio, "sleep", sleep)
    monkeypatch.setattr(llm, "calculate_llm_cost", lambda **kwargs: 0.01)

    async def run(*replies, limit_key="max_tokens", **options):
        script = iter(replies)

        class Provider:
            last_usage_metadata = last_response_metadata = None

            def __init__(self, limit):
                self.limit = limit

            async def get_chat_response(self, *args, **kwargs):
                seen.limits.append(self.limit)
                reply = next(script)
                if isinstance(reply, Exception):
                    raise reply
                text, self.last_response_metadata = reply
                return text

        monkeypatch.setattr(llm, "get_llm", lambda _, **kwargs: Provider(kwargs.get(limit_key)))
        options = {"model": "gpt-5.4", "llm_provider": "openai", **options}
        return await llm.create_chat_completion(
            [{"role": "user", "content": "hi"}], cost_callback=seen.costs.append, **options
        )

    return run, seen


@pytest.mark.parametrize("metadata", [
    {"finish_reason": "length"},
    {"finish_reason": "MAX_TOKENS"},
    {"stop_reason": "max_tokens"},
    {"stopReason": "max_tokens"},
    {"done_reason": "length"},
    {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
])
async def test_cut_off_answer_is_retried_with_twice_the_limit(complete, metadata):
    run, seen = complete
    assert await run(("", metadata), ANSWER) == "answer"
    assert seen.limits == [4000, 8000]
    assert len(seen.costs) == 2
    assert seen.sleeps == []


async def test_second_cut_off_raises_an_error_that_names_the_settings(complete):
    run, seen = complete
    with pytest.raises(RuntimeError, match="STRATEGIC_TOKEN_LIMIT"):
        await run(*[CUT_OFF] * 10)
    assert seen.limits == [4000, 8000]
    assert len(seen.costs) == 2


@pytest.mark.parametrize("options", [
    {"max_tokens": None},
    {"max_tokens": 200_000},
    {"max_attempts": 1},
    {"stream": True, "websocket": object()},
])
async def test_no_retry_when_the_limit_cannot_be_raised(complete, options):
    run, seen = complete
    with pytest.raises(RuntimeError, match="output token limit"):
        await run(*[CUT_OFF] * 10, **options)
    assert len(seen.limits) == 1


async def test_doubled_limit_stays_within_the_guard(complete):
    run, seen = complete
    assert await run(CUT_OFF, ANSWER, max_tokens=150_000) == "answer"
    assert seen.limits == [150_000, 200_000]


@pytest.mark.parametrize("key", ["max_tokens", "max_completion_tokens", "max_output_tokens", "num_predict"])
async def test_limit_from_llm_kwargs_is_doubled(complete, key):
    run, seen = complete
    llm_kwargs = {key: 5000}
    assert await run(CUT_OFF, ANSWER, limit_key=key, llm_kwargs=llm_kwargs) == "answer"
    assert seen.limits == [5000, 10_000]
    assert llm_kwargs == {key: 5000}


@pytest.mark.parametrize("metadata", [
    None,
    {},
    {"finish_reason": "stop"},
    {"incomplete_details": None},
    {"incomplete_details": {"reason": "content_filter"}},
])
async def test_other_empty_answers_keep_all_their_retries(complete, metadata):
    run, seen = complete
    with pytest.raises(RuntimeError, match="Failed to get response from openai API$"):
        await run(*[("", metadata)] * 10)
    assert seen.limits == [4000] * 10


async def test_other_empty_answers_are_still_retried_around_a_cut_off(complete):
    run, seen = complete
    assert await run(EMPTY, CUT_OFF, EMPTY, ANSWER) == "answer"
    assert seen.limits == [4000, 4000, 8000, 8000]


async def test_original_limit_is_used_again_when_the_doubled_one_is_refused(complete):
    run, seen = complete
    assert await run(CUT_OFF, ValueError("max_tokens is too large"), ANSWER) == "answer"
    assert seen.limits == [4000, 8000, 4000]


async def test_cut_off_after_a_refused_limit_raises_the_clear_error(complete):
    run, seen = complete
    with pytest.raises(RuntimeError, match="STRATEGIC_TOKEN_LIMIT"):
        await run(CUT_OFF, ValueError("max_tokens is too large"), *[CUT_OFF] * 8)
    assert seen.limits == [4000, 8000, 4000]


async def test_a_refused_limit_does_not_add_attempts(complete):
    run, seen = complete
    with pytest.raises(RuntimeError, match="Failed to get response from openai API$"):
        await run(CUT_OFF, *[ValueError("down")] * 20)
    assert seen.limits == [4000, 8000] + [4000] * 8


async def test_partial_answer_is_returned_without_a_retry(complete):
    run, seen = complete
    assert await run(("partial", {"finish_reason": "length"})) == "partial"
    assert seen.limits == [4000]


async def test_no_larger_retry_once_the_research_budget_is_spent(complete):
    run, seen = complete
    assert await run(CUT_OFF, ANSWER, research_budget_exceeded=lambda: bool(seen.costs)) == ""
    assert seen.limits == [4000]
