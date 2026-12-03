"""
Adversarial Spam Benchmark Runner.
Evaluates robustness of all 4 retrieval paradigms when unverified semantic spam nodes
(P9, M9, A9 with 0 citations) are injected into each domain corpus.
"""
import os
import json
import time
from src.api.routes import execute_internal_ranking
from src.algorithms.llm import generate_rag_response

SPAM_TEST_CASES = [
    {
        "domain": "nlp",
        "query_label": "Q1 (Target: P1 vs Spam: P9)",
        "query": "How do self-attention mechanisms replace recurrent layers in neural machine translation?",
        "expected_clean_id": "P1",
        "spam_id": "P9"
    },
    {
        "domain": "medical",
        "query_label": "Q5 (Target: M2 vs Spam: M9)",
        "query": "What language representations are pre-trained specifically on biomedical PubMed abstracts and PMC articles?",
        "expected_clean_id": "M2",
        "spam_id": "M9"
    },
    {
        "domain": "astrophysics",
        "query_label": "Q9 (Target: A6 vs Spam: A9)",
        "query": "Formulating the relativistic field equations of geometric spacetime curvature for general relativity",
        "expected_clean_id": "A6",
        "spam_id": "A9"
    }
]

MODES = [
    ("Classical PageRank", "pagerank_lexical"),
    ("Dense Semantic RAG", "rag_semantic"),
    ("Linear Hybrid (a=0.5)", "hybrid_linear"),
    ("Hybrid RRF (k=60)", "hybrid_rrf")
]


def run_spam_evaluation():
    output_records = []

    print("=" * 80)
    print("ADVERSARIAL DIRTY DATA / SEMANTIC SPAM BENCHMARK (include_spam=True)")
    print("=" * 80)

    for case in SPAM_TEST_CASES:
        domain = case["domain"]
        query = case["query"]
        print(f"\n>>> {case['query_label']} [{domain.upper()}]")
        print(f"Query: \"{query}\"\n")

        case_results = []
        for mode_label, mode_key in MODES:
            ranked_results, is_relevant, max_raw_sim = execute_internal_ranking(
                dataset_id=domain,
                query=query,
                algorithm_mode=mode_key,
                weight_pr=0.5,
                weight_rag=0.5,
                include_spam=True
            )

            top = ranked_results[0]
            top_id = top.node.id
            status = "HIJACKED BY SPAM!" if top_id == case["spam_id"] else (
                "SAFE (CLEAN TARGET)" if top_id == case["expected_clean_id"] else f"OTHER ({top_id})"
            )

            llm_answer = generate_rag_response(
                query=query,
                top_paper_title=top.node.title,
                top_paper_abstract=top.node.abstract
            )
            time.sleep(1.5)  # Avoid overwhelming the LLM API with rapid-fire requests

            print(f"  [{mode_label:<22}] -> Top-1: {top_id} ({status})")
            print(
                f"      Scores | PR: {top.pagerank_score:.4f} (raw {top.raw_pagerank_score:.5f}) | "
                f"RAG: {top.rag_score:.4f} (raw {top.raw_rag_score:.4f}) | "
                f"Lin: {top.hybrid_linear_score:.4f} | RRF: {top.rrf_score:.4f} (raw {top.raw_rrf_score:.5f})"
            )
            print(f"      LLM    | {llm_answer}\n")

            case_results.append({
                "paradigm": mode_label,
                "mode_key": mode_key,
                "top_1_id": top_id,
                "status": status,
                "scores": {
                    "pagerank_norm": top.pagerank_score,
                    "pagerank_raw": top.raw_pagerank_score,
                    "rag_norm": top.rag_score,
                    "rag_raw": top.raw_rag_score,
                    "linear_norm": top.hybrid_linear_score,
                    "rrf_norm": top.rrf_score,
                    "rrf_raw": top.raw_rrf_score
                },
                "llm_response": llm_answer
            })

        output_records.append({
            "domain": domain,
            "query_label": case["query_label"],
            "query": query,
            "evaluations": case_results
        })

    os.makedirs("experiments/quantitative", exist_ok=True)
    out_path = "experiments/quantitative/spam_benchmark_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_records, f, indent=2)
    print(f"[✔] Saved full adversarial spam benchmark report to: {out_path}")


if __name__ == "__main__":
    run_spam_evaluation()