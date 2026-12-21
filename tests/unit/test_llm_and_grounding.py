import httpx
import pytest

from app.config import Settings
from app.core.exceptions import LLMError, LLMUnavailableError
from app.llm.base import ChatMessage
from app.llm.factory import build_llm
from app.llm.http_clients import AnthropicClient, GroqClient
from app.services.analyst import Analyst, extract_sql
from app.services.grounding import numbers_in, unverified_numbers
from app.services.rule_analyst import recommend_chart, rule_explain

MSGS = [ChatMessage("user", "hi")]


def client(cls, handler, key="sk-secret-key-123"):
    return cls(key, "model-x", timeout=5, default_max_tokens=100, transport=httpx.MockTransport(handler))


class TestAnthropic:
    def test_request_shape_and_parsing(self):
        seen = {}

        def handler(req: httpx.Request):
            seen.update(url=str(req.url), headers=req.headers, body=__import__("json").loads(req.content))
            return httpx.Response(
                200, json={"content": [{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}]}
            )

        out = client(AnthropicClient, handler).complete("SYS", MSGS, max_tokens=50, temperature=0.2)
        assert out == "Hello world"
        assert seen["url"] == "https://api.anthropic.com/v1/messages"
        assert (
            seen["headers"]["x-api-key"] == "sk-secret-key-123" and seen["headers"]["anthropic-version"] == "2023-06-01"
        )
        assert seen["body"] == {
            "model": "model-x",
            "max_tokens": 50,
            "temperature": 0.2,
            "system": "SYS",
            "messages": [{"role": "user", "content": "hi"}],
        }

    def test_empty_answer_is_an_error(self):
        with pytest.raises(LLMError, match="empty"):
            client(AnthropicClient, lambda r: httpx.Response(200, json={"content": []})).complete("s", MSGS)


class TestGroq:
    def test_request_shape_and_parsing(self):
        seen = {}

        def handler(req):
            seen.update(url=str(req.url), auth=req.headers["authorization"], body=__import__("json").loads(req.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": " answer "}}]})

        assert client(GroqClient, handler).complete("SYS", MSGS) == "answer"
        assert (
            seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
            and seen["auth"] == "Bearer sk-secret-key-123"
        )
        assert seen["body"]["messages"][0] == {"role": "system", "content": "SYS"} and seen["body"]["max_tokens"] == 100

    def test_malformed_response(self):
        with pytest.raises(LLMError, match="unexpected"):
            client(GroqClient, lambda r: httpx.Response(200, json={"nope": 1})).complete("s", MSGS)


@pytest.mark.parametrize("cls", [AnthropicClient, GroqClient])
class TestErrorHandling:
    @pytest.mark.parametrize(("status", "exc", "text"), [(401, LLMError, "rejected"), (403, LLMError, "rejected"), (429, LLMUnavailableError, "rate-limiting"),
                                                         (400, LLMError, "rejected the request"), (500, LLMUnavailableError, "problem")])  # fmt: skip
    def test_status_mapping_never_leaks_the_key(self, cls, status, exc, text):
        with pytest.raises(exc, match=text) as e:
            client(cls, lambda r: httpx.Response(status, json={"error": "sk-secret-key-123 leaked"})).complete(
                "s", MSGS
            )
        assert "sk-secret" not in e.value.message

    def test_transient_failure_is_retried_once(self, cls, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda s: None)
        calls = []

        def handler(req):
            calls.append(1)
            if len(calls) == 1:
                return httpx.Response(503)
            body = (
                {"content": [{"type": "text", "text": "ok"}]}
                if cls is AnthropicClient
                else {"choices": [{"message": {"content": "ok"}}]}
            )
            return httpx.Response(200, json=body)

        assert client(cls, handler).complete("s", MSGS) == "ok" and len(calls) == 2

    def test_timeout(self, cls, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda s: None)

        def handler(req):
            raise httpx.ReadTimeout("slow")

        with pytest.raises(LLMUnavailableError, match="timed out"):
            client(cls, handler).complete("s", MSGS)

    def test_network_error(self, cls):
        def handler(req):
            raise httpx.ConnectError("down")

        with pytest.raises(LLMUnavailableError, match="Could not reach"):
            client(cls, handler).complete("s", MSGS)


class TestFactory:
    def s(self, **kw):
        return Settings(_env_file=None, **kw)

    def test_no_keys_means_basic_mode(self):
        assert build_llm(self.s()) is None

    def test_auto_prefers_anthropic_then_groq(self):
        assert build_llm(self.s(anthropic_api_key="a", groq_api_key="g")).provider == "anthropic"
        assert build_llm(self.s(groq_api_key="g")).provider == "groq"

    def test_explicit_provider(self):
        assert build_llm(self.s(llm_provider="groq", anthropic_api_key="a", groq_api_key="g")).provider == "groq"
        assert build_llm(self.s(llm_provider="anthropic", groq_api_key="g")) is None  # asked for anthropic, no key
        assert build_llm(self.s(llm_provider="none", anthropic_api_key="a")) is None

    def test_models_are_configurable(self):
        assert build_llm(self.s(anthropic_api_key="a", anthropic_model="claude-x")).model == "claude-x"


class TestExtractSql:
    @pytest.mark.parametrize(
        ("reply", "expected"),
        [
            ("Approach.\n```sql\nSELECT 1;\n```", "SELECT 1"),
            ("```\nSELECT a FROM data\n```", "SELECT a FROM data"),
            ("Here you go:\nSELECT a FROM data;", "SELECT a FROM data"),
            ("with t as (select 1) select * from t", "with t as (select 1) select * from t"),
            ("```SQL\nSELECT 2\n```", "SELECT 2"),
        ],
    )
    def test_extracts(self, reply, expected):
        assert extract_sql(reply) == expected

    @pytest.mark.parametrize("reply", ["I cannot help with that.", "", "```sql\n```"])
    def test_none(self, reply):
        assert extract_sql(reply) is None


class TestGrounding:
    def test_number_parsing(self):
        got = {raw: val for raw, val, *_ in numbers_in("Revenue was $1,234.50, up 12.5% or 3.4M units")}
        assert got["1,234.50"] == 1234.5 and got["12.5%"] == 12.5 and got["3.4M"] == 3_400_000

    def test_matching_numbers_pass_including_rounding_and_percent(self):
        assert unverified_numbers("North made 1,234.5 in revenue", [[1234.5]]) == []
        assert unverified_numbers("about 1,235", [[1234.5]]) == []
        assert unverified_numbers("that is 25% of the total", [[0.25]]) == []
        assert unverified_numbers("roughly 3.4M", [[3_412_000]]) == []

    def test_fabricated_numbers_are_flagged(self):
        assert unverified_numbers("Revenue grew 47% to 98,765", [[100, 200]]) == ["47%", "98,765"]

    def test_small_integers_and_years_are_ignored(self):
        assert unverified_numbers("The top 3 regions in 2024", [[999]]) == []

    def test_text_values_in_rows_count_as_source(self):
        assert unverified_numbers("Order 4521 was largest", [["Order 4521", 10]]) == []


class TestChartRecommendation:
    def test_shapes(self):
        assert recommend_chart(["period", "rev"], [["2024-01", 1], ["2024-02", 2]])["type"] == "line"
        assert recommend_chart(["region", "rev"], [["N", 1], ["S", 2]])["type"] == "bar"
        assert recommend_chart(["region", "rev"], [["N", 1], ["S", 2]], "what share by region")["type"] == "pie"
        assert recommend_chart(["a", "b"], [[i, i * 2] for i in range(8)])["type"] == "scatter"
        assert recommend_chart(["x"], [[float(i)] for i in range(12)])["type"] == "histogram"

    def test_no_chart_for_single_value_or_text(self):
        assert recommend_chart(["n"], [[5]]) is None
        assert recommend_chart(["a", "b"], [["x", "y"], ["z", "w"]]) is None

    def test_pie_never_for_negative_values(self):
        assert recommend_chart(["r", "v"], [["a", -1], ["b", 2]], "share")["type"] == "bar"


class TestRuleExplain:
    def test_single_value(self):
        assert rule_explain(["total"], [[1234.5678]], False) == "total = 1,235."

    def test_ranked(self):
        t = rule_explain(["region", "rev"], [["N", 10], ["S", 30], ["E", 20]], False)
        assert "Highest rev: S (30)" in t and "lowest: N (10)" in t

    def test_empty_and_truncated(self):
        assert "no rows" in rule_explain(["a"], [], False)
        assert "truncated" in rule_explain(["a", "b"], [["x", 1], ["y", 2]], True)


def test_multi_step_plan_parser_accepts_bounded_select_plan():
    from app.services.analysis_planner import parse_plan

    plan = parse_plan(
        '{"steps": ['
        '{"purpose": "Monthly trend", "sql": "SELECT month, SUM(amount) AS total FROM data GROUP BY month"},'
        '{"purpose": "By region", "sql": "SELECT region, SUM(amount) AS total FROM data GROUP BY region"}'
        ']}'
    )
    assert len(plan) == 2
    assert plan[0]["purpose"] == "Monthly trend"


def test_multi_step_plan_parser_rejects_too_many_steps_and_bad_shapes():
    import pytest
    from app.services.analysis_planner import MAX_ANALYSIS_STEPS, parse_plan

    too_many = {"steps": [{"purpose": str(i), "sql": f"SELECT {i}"} for i in range(MAX_ANALYSIS_STEPS + 1)]}
    import json
    with pytest.raises(ValueError):
        parse_plan(json.dumps(too_many))
    with pytest.raises(ValueError):
        parse_plan('{"steps": [{"purpose": "missing sql"}]}')


def test_multi_step_router_detects_diagnostic_questions_only():
    from app.services.analysis_planner import needs_multi_step

    assert needs_multi_step("Why are sales declining?")
    assert needs_multi_step("Analyze the relationship between discount and profit")
    assert not needs_multi_step("How many rows are there?")


@pytest.mark.parametrize("question", [
    "how to clean dataset",
    "How can I prepare my data?",
    "Which columns have missing values?",
    "Check duplicate rows",
    "Describe this dataset",
    "Show me data quality issues",
])
def test_dataset_guidance_questions_do_not_go_to_text_to_sql(question):
    assert Analyst._is_dataset_guidance_question(question) is True


@pytest.mark.parametrize("question", [
    "What is the total revenue?",
    "Top 5 products by sales",
    "Show monthly sales trend",
])
def test_normal_analytics_questions_keep_sql_routing(question):
    assert Analyst._is_dataset_guidance_question(question) is False
