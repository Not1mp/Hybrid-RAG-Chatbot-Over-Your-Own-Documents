"""Report tables and charts: retrieval metrics and end-to-end evaluation."""
import math
from time import perf_counter

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import benchmark as bench
import hybrid_search as search
from query_rewrite import rewrite_with_usage

STRATEGIES = {"Dense (FAISS)": search.FAISS_MODE, "BM25 (BM25Plus)": search.BM25_MODE,
              "Hybrid (RRF)": search.FIXED_MODE,
              "Dynamic K": search.DYNAMIC_MODE, "Query rewrite": search.REWRITE_DYNAMIC}
COLORS = ["#7a1c25", "#b84a52", "#2a6b7c", "#455368", "#8a8f99"]


def score(gold, pages):
    seen, hits = set(), []
    for page in pages[:10]:  # each gold page counts once
        hits.append(int(page in gold and page not in seen))
        seen.add(page)
    first = next((i for i, h in enumerate(hits, 1) if h), None)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold), 10) + 1))
    return {"Recall@5": sum(hits[:5]) / len(gold), "Recall@10": sum(hits) / len(gold),
            "Precision@5": sum(hits[:5]) / 5, "MRR@10": 1 / first if first else 0.0,
            "nDCG@10": sum(h / math.log2(i + 1) for i, h in enumerate(hits, 1)) / ideal,
            "Hit@10": float(bool(first))}


def retrieval_metrics(rows, rewrite=True, cache=None):
    cache = {} if cache is None else cache  # keeps rewrites if a later call fails
    labeled = [r for r in rows if r["category"] == "answerable" and bench.gold_pages(r)]
    if not labeled:
        raise ValueError("No answerable rows have a 'PDF p.N' reference.")
    bench.warm_up(list(STRATEGIES.values()))
    version, table = search.corpus_version(), []
    for name, method in STRATEGIES.items():
        if method == search.REWRITE_DYNAMIC and not rewrite:
            continue
        # Dynamic methods are scored on the 5-8 chunks they really select.
        dynamic = method in (search.DYNAMIC_MODE, search.REWRITE_DYNAMIC)
        scores, times, sent = [], [], []
        for row in labeled:
            query, extra = row["question"], 0.0
            if method == search.REWRITE_DYNAMIC:
                if query not in cache:
                    start = perf_counter()
                    new_query, _ = rewrite_with_usage(query)
                    cache[query] = (new_query, perf_counter() - start)
                query, extra = cache[query]
            start = perf_counter()
            chunks, results = search.search_with_query(
                query, method, version, fresh=True, top_k=None if dynamic else 10)
            times.append(1000 * (extra + perf_counter() - start))
            pages = [(chunks[i]["file"], int(chunks[i]["page"])) for _, i in results]
            gold = bench.gold_pages(row)
            used = pages if dynamic else pages[:search.MIN_K]  # chunks given to the LLM
            sent.append(len(used))
            scores.append({**score(gold, pages), "Recall (sent)": len(gold & set(used)) / len(gold)})
        table.append({"Retrieval Strategy": name, **pd.DataFrame(scores).mean().to_dict(),
                      "Chunks sent": float(np.mean(sent)), "Avg ms": float(np.mean(times)), "p95 ms": float(np.percentile(times, 95))})
    return pd.DataFrame(table), len(labeled)


def bars(data, group, series, title):
    return alt.Chart(data, title=title).mark_bar().encode(
        x=alt.X(f"{group}:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset(f"{series}:N", sort=None), y=alt.Y("Value:Q", title=None),
        color=alt.Color(f"{series}:N", sort=None, title=None, scale=alt.Scale(range=COLORS),
                        legend=alt.Legend(orient="bottom")),
        tooltip=[group, series, "Value"])


def retrieval_screen():
    upload = st.file_uploader("Evaluation CSV", type="csv", key="retrieval_csv")
    rewrite = st.checkbox("Include query rewriting (1 Gemini call per question)", value=True)
    if st.button("Measure retrieval", disabled=not upload):
        try:
            with st.spinner("Searching… the first run loads the model."):
                st.session_state.retrieval = retrieval_metrics(
                    bench.read_csv(upload.getvalue()), rewrite,
                    st.session_state.setdefault("rewrites", {}))
        except Exception as error:
            st.error(str(error))
    if "retrieval" not in st.session_state:
        return
    table, count = st.session_state.retrieval
    st.caption(f"{count} labeled questions. Page-level relevance. Dynamic methods return at most 8 chunks.")
    st.dataframe(table.round(4), hide_index=True)
    for names, title in zip([["Recall@5", "MRR@10", "nDCG@10", "Hit@10", "Recall (sent)"], ["Avg ms", "p95 ms"]],
                                 ["A. Ranking Effectiveness", "B. Retrieval Query Latency (ms)"]):
        long = table.melt("Retrieval Strategy", names, "Metric", "Value")
        st.altair_chart(bars(long, "Retrieval Strategy", "Metric", title), width="stretch")
    st.download_button("Download retrieval metrics", table.to_csv(index=False), "retrieval_metrics.csv")


def end_to_end(paired):
    summary, rates, counts = {}, [], []
    for method, data in paired.groupby("method", sort=False):
        n = len(data)
        grades = {g: int((data["grade"] == g).sum()) for g in ("Correct", "Partial", "Incorrect")}
        recall = data["recall"].dropna()
        found, labeled = int((recall > 0).sum()), len(recall)
        page = 100 * found / labeled if labeled else 0.0
        correct = 100 * grades["Correct"] / n
        summary[method] = [f"{grades['Correct']} / {n} ({correct:.1f}%)", str(grades["Partial"]),
                           str(grades["Incorrect"]), f"{data['k'].mean():.2f}",
                           f"{found} / {labeled} ({page:.1f}%)" if labeled else "—"]
        rates += [{"Metric": "Fully correct %", "Method": method, "Value": correct},
                  {"Metric": "Ref. page retrieved %", "Method": method, "Value": page}]
        counts += [{"Grade": g, "Method": method, "Value": v} for g, v in grades.items()]
    st.subheader(f"{paired['id'].nunique()}-Question End-to-End Evaluation")
    st.table(pd.DataFrame(summary, index=["Fully correct answers", "Partial answers", "Incorrect answers",
                                          "Average chunks passed to generator", "Reference page retrieved"]))
    left, right = st.columns(2)
    left.altair_chart(bars(pd.DataFrame(rates), "Metric", "Method", "A. Accuracy & Page Retrieval"),
                      width="stretch")
    right.altair_chart(bars(pd.DataFrame(counts), "Grade", "Method", "B. LLM-as-a-Judge Grade Counts"),
                       width="stretch")