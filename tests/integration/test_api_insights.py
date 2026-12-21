import io
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.exceptions import LLMUnavailableError
from app.services.grounding import unverified_numbers

URL = "/api/v1/datasets"


def sales_frame(
    months=24, growth=0.05, regions=(0.5, 0.3, 0.2), spike=None, seed=3, end_day=28, per_month=40
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(months):
        start = pd.Timestamp("2023-01-01") + pd.DateOffset(months=m)
        for _ in range(per_month):
            region = rng.choice(["North", "South", "West"], p=regions)
            units = int(rng.integers(1, 6))
            price = 20 * (1 + growth) ** m * rng.uniform(0.95, 1.05)
            rev = units * price * (4 if spike == m and region == "North" else 1)
            rows.append(
                {
                    "order_date": (start + pd.Timedelta(days=int(rng.integers(0, end_day)))).strftime("%Y-%m-%d"),
                    "region": region,
                    "units": units,
                    "revenue": round(rev, 2),
                }
            )
    return pd.DataFrame(rows)


def upload_df(client, df, name="sales.csv"):
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    r = client.post(URL, files={"file": (name, buf.getvalue().encode(), "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()["dataset"]["id"]


def gen(client, ds, **body):
    r = client.post(f"{URL}/{ds}/insights", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def facts_of(result, kind):
    return [f for f in result["facts"] if f["type"] == kind]


# ============================================================ deterministic engine
class TestFacts:
    def test_growth_is_detected_and_quantified(self, client):
        r = gen(client, upload_df(client, sales_frame(growth=0.05)))
        (trend,) = facts_of(r, "trend")
        d = trend["data"]
        assert d["direction"] == "growing" and d["grain"] == "month" and d["n_periods"] == 24 and d["r2"] > 0.9
        assert 90 < d["fitted_change_pct"] < 140  # 1.05**23 = 3.07x; a % of the AVERAGE level, not of the start
        assert (
            r["generator"] == "rules" and r["meta"]["measure"] == "revenue" and r["meta"]["date_column"] == "order_date"
        )

    def test_decline_is_detected_and_prioritised(self, client):
        r = gen(client, upload_df(client, sales_frame(growth=-0.03)))
        assert facts_of(r, "trend")[0]["data"]["direction"] == "declining"
        top = r["recommendations"][0]
        assert (
            top["priority"] == "high"
            and "decline" in top["text"]
            and top["fact_ids"] == [facts_of(r, "trend")[0]["id"]]
        )

    def test_flat_series_makes_no_growth_claim(self, client):
        r = gen(client, upload_df(client, sales_frame(growth=0.0)))
        assert facts_of(r, "trend")[0]["data"]["direction"] == "flat"
        assert not any("growth" in x["text"].lower() and "scale" in x["text"].lower() for x in r["recommendations"])

    def test_totals_match_pandas(self, client):
        df = sales_frame()
        r = gen(client, upload_df(client, df))
        ov = facts_of(r, "overview")[0]["data"]
        assert ov["total"] == pytest.approx(df.revenue.sum(), rel=1e-6) and ov["records"] == len(df)
        mix = facts_of(r, "segment_mix")[0]["data"]
        exp = (df.groupby("region").revenue.sum() / df.revenue.sum() * 100).sort_values(ascending=False)
        assert mix["top"] == exp.index[0] and mix["top_share_pct"] == pytest.approx(exp.iloc[0], abs=0.1)

    def test_anomalous_month_is_flagged_with_the_real_driver(self, client):
        r = gen(client, upload_df(client, sales_frame(spike=14)))
        (a,) = [f for f in facts_of(r, "anomaly")]
        assert a["data"]["period"] == "2024-03" and a["data"]["modified_z"] > 3.5
        assert a["data"]["driver"]["value"] == "North" and a["data"]["driver"]["share_of_gap_pct"] > 80
        assert "North" in a["text"] and "unusually high" in a["text"]
        assert any("Review 2024-03" in x["text"] for x in r["recommendations"])

    def test_no_anomaly_claimed_in_clean_data(self, client):
        assert facts_of(gen(client, upload_df(client, sales_frame())), "anomaly") == []

    def test_partial_edge_months_are_excluded_not_reported_as_declines(self, client):
        df = sales_frame(months=12, growth=0.02)
        df = df[df.order_date <= "2023-12-10"]  # last month is only 10 days long
        r = gen(client, upload_df(client, df))
        assert any("last period" in w and "excluded" in w for w in r["warnings"])
        assert facts_of(r, "trend")[0]["data"]["last_period"] == "2023-11"

    def test_short_history_makes_no_trend_claim(self):
        """Below six periods the engine must describe the limitation instead of inventing a trend."""
        from app.services.insights import Facts, _trend_facts

        facts = Facts()
        series = pd.Series([10.0, 12, 11, 15, 14], index=pd.period_range("2024-01", periods=5, freq="M"))
        _trend_facts(facts, series, "month", "revenue", "sum")
        assert [f["type"] for f in facts.items] == ["trend_insufficient"]
        assert "at least 6" in facts.items[0]["text"] and "growing" not in facts.items[0]["text"]

    def test_date_range_under_two_weeks_gives_a_warning_not_a_trend(self, client):
        r = gen(client, upload_df(client, sales_frame(months=1, end_day=8)))
        assert facts_of(r, "trend") == [] and any("too short" in w for w in r["warnings"])

    def test_weekly_grain_for_medium_histories_excludes_partial_weeks(self, client):
        r = gen(client, upload_df(client, sales_frame(months=4, growth=0.0)))
        (t,) = facts_of(r, "trend")
        assert t["data"]["grain"] == "week" and any("partly covered" in w for w in r["warnings"])
        assert abs(t["data"]["change_first_to_last_pct"]) < 60  # no spurious +700% from a half-empty edge week

    def test_concentration_is_flagged(self, client):
        r = gen(client, upload_df(client, sales_frame(regions=(0.8, 0.1, 0.1))))
        mix = facts_of(r, "segment_mix")[0]
        assert mix["data"]["concentrated"] and mix["severity"] == "warning"
        assert any("concentration" in x["text"] for x in r["recommendations"])

    def test_price_volume_decomposition_is_arithmetically_right(self, client):
        df = sales_frame(growth=0.04)
        r = gen(client, upload_df(client, df))
        d = facts_of(r, "price_volume")[0]["data"]
        df["p"] = pd.to_datetime(df.order_date).dt.to_period("M")
        g = df.groupby("p").agg(rev=("revenue", "sum"), q=("units", "sum"))
        assert d["revenue_change_pct"] == pytest.approx(100 * (g.rev.iloc[-1] / g.rev.iloc[0] - 1), abs=0.1)
        assert d["quantity_change_pct"] == pytest.approx(100 * (g.q.iloc[-1] / g.q.iloc[0] - 1), abs=0.1)
        # (1 + rev) = (1 + qty) * (1 + per-unit), the identity the decomposition rests on
        assert (1 + d["revenue_change_pct"] / 100) == pytest.approx(
            (1 + d["quantity_change_pct"] / 100) * (1 + d["per_unit_change_pct"] / 100), rel=0.01
        )

    def test_segment_momentum(self, client):
        df = sales_frame(growth=0.0)
        boost = df.region.eq("West") * (pd.to_datetime(df.order_date).dt.year == 2024)
        df.loc[boost.astype(bool), "revenue"] *= 3
        r = gen(client, upload_df(client, df))
        d = facts_of(r, "segment_growth")[0]["data"]
        assert d["fastest"] == "West" and d["fastest_pct"] > d["slowest_pct"] + 10

    def test_driver_correlation_is_reported_with_caution(self, client):
        r = gen(client, upload_df(client, sales_frame()))
        d = facts_of(r, "driver")
        assert d and "does not show cause" in d[0]["text"]

    def test_pareto_fact(self, client):
        rng = np.random.default_rng(1)
        v = np.r_[rng.uniform(1, 5, 90), rng.uniform(500, 900, 10)]
        r = gen(client, upload_df(client, pd.DataFrame({"revenue": v, "k": rng.choice(["a", "b"], 100)})))
        assert facts_of(r, "pareto")[0]["data"]["top10_share_pct"] > 90

    def test_data_quality_fact_when_dirty(self, client):
        df = sales_frame(months=8)
        df.loc[::3, "units"] = np.nan
        r = gen(client, upload_df(client, df))
        assert facts_of(r, "data_quality") and any("clean the data" in x["text"] for x in r["recommendations"])

    def test_no_date_column_means_no_time_claims(self, client):
        r = gen(client, upload_df(client, sales_frame().drop(columns="order_date")))
        assert not facts_of(r, "trend") and facts_of(r, "segment_mix")
        assert not any("trend" in f["type"] for f in r["facts"])

    def test_no_numeric_columns(self, client):
        r = gen(client, upload_df(client, pd.DataFrame({"a": list("xyz") * 20, "b": list("pq") * 30})))
        assert any("No numeric measure" in w for w in r["warnings"]) and "not enough" in r["executive_summary"]

    def test_every_recommendation_and_insight_cites_real_facts(self, client):
        r = gen(client, upload_df(client, sales_frame(spike=10, growth=-0.02)))
        ids = {f["id"] for f in r["facts"]}
        assert r["recommendations"] and r["insights"]
        for item in r["recommendations"] + r["insights"]:
            assert item["fact_ids"] and set(item["fact_ids"]) <= ids

    def test_fact_texts_only_contain_numbers_from_their_data(self, client):
        """The engine's own prose must be consistent with its own numbers."""
        r = gen(client, upload_df(client, sales_frame(spike=14)))
        for f in r["facts"]:
            if f["type"] in ("trend", "latest_change", "segment_mix", "anomaly", "extremes"):
                assert unverified_numbers(f["text"], [f["data"]]) == [], f["text"]

    def test_deterministic(self, client):
        ds = upload_df(client, sales_frame(spike=5))
        a, b = gen(client, ds), gen(client, ds)
        assert a["facts"] == b["facts"] and a["executive_summary"] == b["executive_summary"]

    def test_overrides_and_validation(self, client):
        ds = upload_df(client, sales_frame())
        r = gen(client, ds, measure="units", dimensions=["region"])
        assert r["meta"]["measure"] == "units" and r["meta"]["dimensions"] == ["region"]
        assert client.post(f"{URL}/{ds}/insights", json={"measure": "region"}).status_code == 400
        assert client.post(f"{URL}/{ds}/insights", json={"date_column": "units"}).status_code == 400
        assert client.post(f"{URL}/{ds}/insights", json={"dimensions": ["nope"]}).status_code == 400
        assert client.post(f"{URL}/{ds}/insights", json={"evil": 1}).status_code == 422

    def test_uses_cleaned_source(self, client):
        spikes = pd.DataFrame(
            {"order_date": ["2023-05-05"] * 3, "region": ["North"] * 3, "units": [1] * 3, "revenue": [90000.0] * 3}
        )
        ds = upload_df(client, pd.concat([sales_frame(months=10), spikes]))
        client.post(f"{URL}/{ds}/cleaning/apply", json={"config": {"outliers": {"action": "remove"}}})
        assert gen(client, ds, source="cleaned")["meta"]["rows"] < gen(client, ds, source="original")["meta"]["rows"]


# ================================================================== AI narrative
class TestAiNarrative:
    def reply(self, ids, **over):
        body = {
            "executive_summary": "Revenue is growing steadily.",
            "insights": [{"text": "Revenue shows a clear upward trend.", "fact_ids": [ids["trend"]]}],
            "recommendations": [
                {"text": "Investigate what drives growth.", "fact_ids": [ids["trend"]], "priority": "high"}
            ],
        } | over
        return json.dumps(body)

    def ids(self, client, df):
        ds = upload_df(client, df)
        facts = gen(client, ds, use_ai=False)["facts"]
        return ds, {f["type"]: f["id"] for f in facts}

    def test_ai_narrative_replaces_rules_and_keeps_baseline(self, make_ai_client):
        c, llm = make_ai_client()
        ds, ids = self.ids(c, sales_frame())
        llm.replies = [self.reply(ids)]
        r = gen(c, ds)
        assert r["generator"] == "llm:fake" and r["executive_summary"] == "Revenue is growing steadily."
        assert r["insights"][0]["fact_ids"] == [ids["trend"]] and r["baseline"]["recommendations"]
        assert r["warnings"] == [] and len(r["facts"]) > 5
        sent = llm.calls[0]["messages"][0].content
        assert sent.startswith("FACTS:") and ids["trend"] in sent and "ONLY" in llm.calls[0]["system"]

    def test_use_ai_false_never_calls_the_model(self, make_ai_client):
        c, llm = make_ai_client()
        gen(c, upload_df(c, sales_frame()), use_ai=False)
        assert llm.calls == []

    def test_items_citing_nonexistent_facts_are_dropped(self, make_ai_client):
        c, llm = make_ai_client()
        ds, ids = self.ids(c, sales_frame())
        llm.replies = [
            self.reply(
                ids,
                insights=[
                    {"text": "Good one.", "fact_ids": [ids["trend"]]},
                    {"text": "Invented claim.", "fact_ids": ["F999"]},
                    {"text": "No cite.", "fact_ids": []},
                ],
            )
        ]
        r = gen(c, ds)
        assert [i["text"] for i in r["insights"]] == ["Good one."] and sum("dropped" in w for w in r["warnings"]) == 2

    def test_fabricated_numbers_are_flagged(self, make_ai_client):
        c, llm = make_ai_client()
        ds, ids = self.ids(c, sales_frame())
        llm.replies = [self.reply(ids, executive_summary="Revenue rose 777% to 31,415,926 thanks to the new campaign.")]
        r = gen(c, ds)
        assert any("777%" in w and "31,415,926" in w for w in r["warnings"])

    def test_real_numbers_from_facts_are_not_flagged(self, make_ai_client):
        c, llm = make_ai_client()
        ds, ids = self.ids(c, sales_frame())
        facts = {f["type"]: f for f in gen(c, ds, use_ai=False)["facts"]}
        total = facts["overview"]["data"]["total"]
        llm.replies = [self.reply(ids, executive_summary=f"Total revenue was {total:,.0f} across the period.")]
        assert gen(c, ds)["warnings"] == []

    @pytest.mark.parametrize(
        "bad",
        [
            "Sorry, I cannot do that.",
            "{not json",
            json.dumps({"executive_summary": "", "insights": []}),
            json.dumps({"insights": "x"}),
        ],
    )
    def test_unusable_replies_fall_back_to_rules(self, make_ai_client, bad):
        c, llm = make_ai_client()
        ds, _ = self.ids(c, sales_frame())
        llm.replies = [bad]
        r = gen(c, ds)
        assert r["generator"] == "rules" and r["recommendations"] and any("rule-based" in w for w in r["warnings"])

    def test_provider_outage_falls_back(self, make_ai_client):
        c, llm = make_ai_client()
        ds, _ = self.ids(c, sales_frame())
        llm.replies = [LLMUnavailableError("The fake AI service timed out.")]
        r = gen(c, ds)
        assert r["generator"] == "rules" and any("timed out" in w for w in r["warnings"])

    def test_json_wrapped_in_prose_or_fences_is_accepted(self, make_ai_client):
        c, llm = make_ai_client()
        ds, ids = self.ids(c, sales_frame())
        llm.replies = ["Here you go:\n```json\n" + self.reply(ids) + "\n```"]
        assert gen(c, ds)["generator"] == "llm:fake"


# ===================================================================== persistence
class TestRuns:
    def test_list_get_export(self, client):
        ds = upload_df(client, sales_frame(spike=14), "Q-sales.csv")
        a, b = gen(client, ds), gen(client, ds, measure="units")
        runs = client.get(f"{URL}/{ds}/insights").json()
        assert [r["run_id"] for r in runs] == [b["run_id"], a["run_id"]]
        full = client.get(f"{URL}/{ds}/insights/{a['run_id']}").json()
        assert full["facts"] == a["facts"]
        md = client.get(f"{URL}/{ds}/insights/{a['run_id']}/export.md")
        assert md.status_code == 200 and md.headers["content-type"].startswith("text/markdown")
        assert "attachment" in md.headers["content-disposition"] and "insights.md" in md.headers["content-disposition"]
        assert "# Business insights: Q-sales" in md.text and "## Supporting facts" in md.text and "2024-03" in md.text
        assert "not proven causes" in md.text

    def test_isolation_and_auth(self, client, other_client):
        ds = upload_df(client, sales_frame(months=8))
        run = gen(client, ds)["run_id"]
        for method, path, kw in [
            ("post", "", {"json": {}}),
            ("get", "", {}),
            ("get", f"/{run}", {}),
            ("get", f"/{run}/export.md", {}),
        ]:
            assert getattr(other_client, method)(f"{URL}/{ds}/insights{path}", **kw).status_code == 404
        assert TestClient(client.app).post(f"{URL}/{ds}/insights", json={}).status_code == 401
        assert client.get(f"{URL}/{ds}/insights/not-a-run").status_code == 404
