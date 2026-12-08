import csv
import hashlib
import json
import os

import altair as alt
import pandas as pd
import streamlit as st
from filelock import FileLock, Timeout

import benchmark as bench
import metrics
import hybrid_search as search
import run_store as store
from answer import MODEL_NAME


def ask_screen():
    with st.form("ask"):
        question = st.text_input("Question about your indexed PDFs")
        method = st.selectbox("Search method", search.METHODS, index=2)
        submitted = st.form_submit_button("Ask")
    if not submitted:
        return
    if not question.strip():
        st.warning("Enter a question.")
        return
    try:
        with st.spinner("Finding passages and writing the answer…"):
            item = bench.make_answer({"question": question, "source_pdf": "", "reference": ""},
                                     method, {}, evaluation=False)
    except Exception as error:
        st.error(str(error))
        return
    st.write(item["answer"])
    st.caption(f"Rewrite {item['rewrite_s']:.2f}s · Search {item['retrieval_s']:.2f}s · "
               f"Answer {item['generation_s']:.2f}s · Total {item['query_s']:.2f}s · {item['k']} chunks")
    if method == search.REWRITE_DYNAMIC:
        st.write("Search query", item["query"])
    evidence(item, set())


def evidence(item, gold):
    for rank, source in enumerate(item.get("sources", []), 1):
        page = (source["file"], int(source["page"]))
        mark = " ★ Gold page" if page in gold else ""
        with st.expander(f"[S{rank}] {page[0]} · PDF p.{page[1]} · chunk {source['id']}{mark}"):
            st.write(source["text"])


def run_batch(run, config, first):
    lock = FileLock(str(store.DB.parent / f"run-{run}.lock"), timeout=0)
    try:
        with lock:
            config, rows, saved, _ = store.load_run(run)
            methods = config["methods"]
            current = store.settings(config["judge"], methods)
            if any(config.get(k) != value for k, value in current.items()):
                st.error("Code, model settings or indexed documents changed. Start a new run.")
                return
            targets = rows[:1] if first else rows
            with st.spinner("Loading the search model (slow the first time)…"):
                bench.warm_up(methods)
            progress = st.progress(0.0)
            for number, row in enumerate(targets):
                pair = saved.setdefault(row["id"], {})
                # Rotate the first method to spread API-order effects across the run.
                offset = number % len(methods)
                for method in methods[offset:] + methods[:offset]:
                    item = pair.get(method, {})
                    if "grade" in item:
                        continue
                    with st.spinner(f"{row['id']} · {method}"):
                        try:
                            if "answer" not in item:
                                retries = item.get("failures", 0)
                                item = bench.make_answer(row, method, pair)
                                item["failures"] = retries
                                pair[method] = item
                                store.checkpoint(run, row["id"], method, item)
                            bench.finish_grade(row, item, pair, config["judge"])
                            item.pop("failed_stage", None)
                            store.checkpoint(run, row["id"], method, item)
                        except Exception as error:
                            item["failures"] = item.get("failures", 0) + 1
                            item["failed_stage"] = "judge" if "answer" in item else "query"
                            store.checkpoint(run, row["id"], method, item)
                            st.error(f"Paused at {row['id']} / {method}: {error}. Resume this run to retry.")
                            return
                progress.progress((number + 1) / len(targets))
    except Timeout:
        st.info("A previous attempt is still finishing and holds this run. Wait up to 2 minutes and retry, or stop Streamlit (Ctrl+C) and start it again.")
    except Exception as error:
        st.error(str(error))


def results_table(rows, saved, methods):
    records = []
    for row in rows:
        for method in methods:
            item = saved.get(row["id"], {}).get(method, {})
            if "grade" in item:
                records.append({**row, **item, "method": method, "type": bench.question_type(row)})
    table = pd.DataFrame(records)
    # All-empty columns are otherwise "object" type and break averages.
    for col in ("recall", "precision5", "rr", "prompt_tokens", "total_tokens"):
        if col in table:
            table[col] = table[col].astype(float)
    return table


def percent(series):
    return 100 * series.mean()


def leaderboard(paired):
    summary = []
    for method, data in paired.groupby("method", sort=False):
        missing = data[data["category"] == "not_in_document"]
        answerable = data[data["category"] == "answerable"]
        direct = data[data["reused_from"] == ""]
        summary.append({
            "Method": method, "Questions": len(data), "Labeled": data["recall"].count(),
            "Fully correct %": percent(data["grade"] == "Correct"),
            "Half-credit score %": percent(data["points"]),
            "Correct": (data["grade"] == "Correct").sum(), "Partial": (data["grade"] == "Partial").sum(),
            "Incorrect": (data["grade"] == "Incorrect").sum(),
            "Recall %": percent(data["recall"]), "Page precision @5 %": percent(data["precision5"]),
            "MRR": data["rr"].mean(), "Median s": data["query_s"].median(),
            "P95 s": data["query_s"].quantile(.95), "Fresh median s": direct["query_s"].median(),
            "Fresh P95 s": direct["query_s"].quantile(.95), "Reused": len(data)-len(direct),
            "Rewrite median s": data["rewrite_s"].median(), "Search median s": data["retrieval_s"].median(),
            "Answer median s": data["generation_s"].median(), "Avg chunks": data["k"].mean(),
            "Avg prompt tokens": data["prompt_tokens"].mean(), "Avg total tokens": data["total_tokens"].mean(),
            "Avg query calls": data["query_calls"].mean(), "Actual query calls": data["actual_calls"].sum(),
            "Judge calls": data["judge_calls"].sum(), "Missing-info Qs": len(missing),
            "Missing-info refused %": percent(missing["refused"]),
            "Answerable Qs": len(answerable), "Wrong refusal %": percent(answerable["refused"]),
        })
    return pd.DataFrame(summary)


def download(label, table, filename):
    st.download_button(label, table.to_csv(index=False).encode("utf-8-sig"), filename, "text/csv")


def show_leaderboard(paired):
    if paired.empty:
        st.info("Complete one question across all selected methods for the leaderboard.")
        return
    scores = leaderboard(paired)
    st.dataframe(scores.round(3), hide_index=True)
    metric = st.radio("Answer quality for the chart", ["Half-credit score %","Fully correct %"], horizontal=True)
    chart = alt.Chart(scores).mark_circle(size=130).encode(
        x=alt.X("Median s:Q", title="Median query time (seconds)"),
        y=alt.Y(metric+":Q", scale=alt.Scale(domain=[0,100])),
        color="Method:N", tooltip=["Method", "Fully correct %", "Half-credit score %", "Median s", "P95 s"])
    st.altair_chart(chart, width="stretch")
    near_best = scores[scores[metric] >= scores[metric].max() - 2]
    fastest = near_best.sort_values(["Median s","Avg query calls"]).iloc[0]
    st.write(f"Fastest within 2 percentage points of the best {metric}: {fastest['Method']}.")
    st.bar_chart(scores.set_index("Method")[["Recall %", "Page precision @5 %"]], stack=False)
    st.caption("Recall uses all selected pages. Precision compares distinct pages in the first five chunks. "
               "MRR averages 1 / first gold chunk rank, counting a miss as zero. Unlabeled rows are excluded. "
               "Median and p95 include the original generation duration for reused answers. Fresh columns exclude "
               "those estimates. Timings exclude grading. Token and call averages describe a standalone query; "
               "actual query and judge calls count successful application requests during the benchmark.")
    download("Download leaderboard", scores, "leaderboard.csv")


def compare_methods(all_rows, methods):
    if len(methods) < 2 or all_rows.empty:
        st.info("Complete two methods to compare their answers.")
        return
    a = st.selectbox("Method A", methods)
    b = st.selectbox("Method B", [m for m in methods if m != a])
    cols = ["id","question","grade","points","query_s"]
    joined = all_rows[all_rows.method == a][cols].merge(
        all_rows[all_rows.method == b][cols[0:1]+cols[2:]], on="id", suffixes=("_A","_B"))
    if joined.empty:
        st.info("No shared completed questions yet.")
        return
    joined["Winner"] = "Tie"
    joined.loc[joined.points_A > joined.points_B, "Winner"] = "A"
    joined.loc[joined.points_A < joined.points_B, "Winner"] = "B"
    only_a = ((joined.grade_A == "Correct") & (joined.grade_B != "Correct")).sum()
    only_b = ((joined.grade_B == "Correct") & (joined.grade_A != "Correct")).sum()
    diff = 100 * (joined.points_B - joined.points_A).mean()
    seconds = joined.query_s_B.median() - joined.query_s_A.median()
    st.write(f"{len(joined)} paired questions · Only A fully correct: {only_a} · Only B fully correct: {only_b}")
    st.write(f"B minus A: {diff:+.2f} percentage points in half-credit score; {seconds:+.2f}s in median latency.")
    choice = st.radio("Show half-credit outcomes", ["All","A","B","Tie"], horizontal=True)
    st.dataframe(joined if choice == "All" else joined[joined.Winner == choice], hide_index=True)


def hint(item):
    if item["recall"] is None:
        return "Judge or refusal review"
    if item["recall"] == 0:
        return "Retrieval miss on labeled pages"
    if item["recall"] < 1:
        return "Partial evidence retrieved"
    return "Generation or judge review"


def inspect_row(run, row, method, item, reviews, location):
    st.write("Question", row["question"])
    st.write("Expected", row["expected_answer"])
    st.write("Search query", item["query"])
    st.write("Answer", item["answer"])
    st.write("Judge", item["grade"] + " — " + item["reason"])
    st.caption(f"Reference: {row['reference']} · First gold rank: {item['first_rank'] or '—'}")
    evidence(item, bench.gold_pages(row))
    choices = ["Unreviewed","Agree with judge","Judge doubt","Retrieval miss","Generation miss"]
    key = (row["id"],method)
    previous = reviews.get(key, choices[0])
    selected = st.selectbox("Human review", choices, index=choices.index(previous),
                            key=f"review-{location}-{run}-{key}")
    if st.button("Save human review", key=f"save-{location}-{run}-{key}"):
        store.save_review(run, *key, selected)
        reviews[key] = selected
        st.success("Review saved.")


def dashboard(run, config, rows, saved, reviews):
    methods = config["methods"]
    table = results_table(rows, saved, methods)
    paired = table
    if not table.empty:
        count = table.groupby("id")["method"].transform("count")
        paired = table[count == len(methods)]
    tabs = st.tabs(["Leaderboard","By question type","Compare two methods","Failures","Question inspector","Run history"])
    with tabs[0]:
        if not paired.empty:
            metrics.end_to_end(paired)
        show_leaderboard(paired)
        if not table.empty:
            details = table.copy()
            details["human_review"] = [reviews.get((r.id,r.method),"Unreviewed") for r in table.itertuples()]
            for col in ["ids","sources","answer_usage","rewrite_usage","judge_usage"]:
                details[col] = details[col].map(lambda v: json.dumps(v, ensure_ascii=False))
            download("Download per-question data", details, f"run_{run}_details.csv")
    with tabs[1]:
        if not paired.empty:
            by_type = paired.assign(correct=paired.grade == "Correct").groupby(["type","method"]).agg(
                questions=("id","count"), fully_correct=("correct",percent), half_credit=("points",percent))
            st.dataframe(by_type.round(2))
    with tabs[2]:
        compare_methods(table, methods)
    with tabs[3]:
        failed = [(r,m) for r in rows for m in methods
                  if saved.get(r["id"],{}).get(m,{}).get("grade") in ("Incorrect","Partial")]
        if failed:
            idx = st.selectbox("Inspect a partial or incorrect answer",range(len(failed)),
                               format_func=lambda i: failed[i][0]["id"]+" · "+failed[i][1])
            row, method = failed[idx]
            item = saved[row["id"]][method]
            st.write("Diagnostic hint", hint(item))
            inspect_row(run,row,method,item,reviews,"failures")
        else:
            st.info("No partial or incorrect grades recorded.")
    with tabs[4]:
        qid = st.selectbox("Question ID", [r["id"] for r in rows])
        row = next(r for r in rows if r["id"] == qid)
        st.write(row["question"])
        st.write("Expected", row["expected_answer"])
        for col, method in zip(st.columns(len(methods)), methods):
            with col:
                item = saved.get(qid,{}).get(method,{})
                st.markdown("**"+method+"**")
                st.write(item.get("grade","Pending"))
                if "answer" in item:
                    st.write(item["answer"])
                    st.caption(f"{item['k']} chunks · {item['query_s']:.2f}s")
        available = [m for m in methods if "grade" in saved.get(qid,{}).get(m,{})]
        if available:
            method = st.selectbox("Review evidence and grade",available)
            inspect_row(run,row,method,saved[qid][method],reviews,"inspector")
    with tabs[5]:
        st.dataframe(pd.DataFrame(store.history(), columns=["Run","Created (UTC)","Dataset"]), hide_index=True)
        st.write("Selected run settings", config)
        st.caption("Use the saved-run selector above to reopen a snapshot or resume a paused run.")


def evaluate():
    with st.expander("Start a new benchmark",expanded=not bool(store.history())):
        upload = st.file_uploader("Evaluation CSV",type="csv")
        methods = st.multiselect("Methods", search.METHODS,default=search.METHODS)
        judge = st.text_input("Separate Gemini judge model",value=os.getenv("JUDGE_MODEL","gemini-3.6-flash")).strip()
        if st.button("Create run",disabled=not upload or not methods):
            try:
                if not judge or judge.removeprefix("models/") == MODEL_NAME.removeprefix("models/"):
                    raise ValueError("Choose a different judge model from the answer model.")
                data = upload.getvalue()
                rows = bench.read_csv(data)
                config = store.settings(judge, methods)
                config["csv_sha256"] = hashlib.sha256(data).hexdigest()
                st.session_state.active_run = store.create_run(upload.name,config,rows)
            except (ValueError,OSError,csv.Error) as error:
                st.error(str(error))
    runs = store.history()
    if not runs:
        return
    names = {i:f"#{i} · {name} · {created}" for i,created,name in runs}
    run = st.selectbox("Saved run", list(names), format_func=names.get,key="active_run")
    config,rows,saved,reviews = store.load_run(run)
    target = st.radio("Questions",["First question","All remaining"],horizontal=True)
    if st.button("Run / resume"):
        run_batch(run, config, target == "First question")
        config,rows,saved,reviews = store.load_run(run)
    items = [v for pair in saved.values() for v in pair.values()]
    graded = sum("grade" in v for v in items)
    failures = sum(v.get("failures",0) for v in items)
    st.caption(f"{graded}/{len(rows)*len(config['methods'])} method answers graded · {failures} interrupted attempts")
    dashboard(run, config, rows, saved, reviews)


def main():
    st.set_page_config(page_title="Hybrid RAG Chatbot", layout="wide")
    st.title("Hybrid RAG Chatbot")
    page = st.sidebar.radio("Open",["Ask your PDFs","Evaluate methods","Retrieval metrics"])
    if page == "Ask your PDFs":
        ask_screen()
    elif page == "Retrieval metrics":
        metrics.retrieval_screen()
    else:
        evaluate()


if __name__ == "__main__":
    main()
