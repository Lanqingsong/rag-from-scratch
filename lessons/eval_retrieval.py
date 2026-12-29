"""第 20 课：用同一批题比较 BM25、向量、RRF 和重排。"""
import argparse
from collections import Counter, defaultdict
import json
from math import sqrt
from pathlib import Path
import re
from statistics import mean
import sys
from time import perf_counter

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from splitters import create_splitter

DATA = Path(__file__).with_name("retrieval_eval")
METHODS = ("BM25", "Vector", "RRF", "RRF+Rerank")


def tokenize(text):
    """中文按字，英文、数字和错误码按连续词切分。"""
    return re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", text.lower())


def features(text):
    """离线对照使用字符特征，便于观察词面匹配的局限。"""
    tokens = tokenize(text)
    return Counter(tokens + list(zip(tokens, tokens[1:])))


def cosine(left, right):
    numerator = sum(value * right.get(key, 0) for key, value in left.items())
    norm = sqrt(sum(v * v for v in left.values()) * sum(v * v for v in right.values()))
    return numerator / norm if norm else 0.0


def rank(scores, limit):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:limit]


def fuse_rrf(vector_ids, bm25_ids, limit, rrf_k=60):
    """沿用主项目的 RRF 公式，用当前索引内的编号标识块。"""
    scores = defaultdict(float)
    for ids in (vector_ids, bm25_ids):
        for position, index in enumerate(ids, start=1):
            scores[index] += 1 / (rrf_k + position)
    return sorted(scores, key=scores.get, reverse=True)[:limit]


def offline_rerank(query, candidates, docs):
    tokens = tokenize(query)
    bigrams = set(zip(tokens, tokens[1:]))

    def score(index):
        text_tokens = tokenize(docs[index].page_content)
        body_bigrams = set(zip(text_tokens, text_tokens[1:]))
        return len(bigrams & body_bigrams)

    return sorted(candidates, key=score, reverse=True)


def load_data(strategy, chunk_size, overlap):
    docs = [
        Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name})
        for path in sorted(DATA.glob("*.md"))
    ]
    cases = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
    for case in cases:
        for item in case["evidence"]:
            if not any(doc.metadata["source"] == item["source"] and
                       item["quote"] in doc.page_content for doc in docs):
                raise ValueError(f"{case['id']} 的证据在原始文档中找不到：{item}")
    splitter = create_splitter({
        "strategy": strategy, "heading_level": 3,
        "chunk_size": chunk_size, "chunk_overlap": overlap,
    })
    return splitter.split_documents(docs), cases


def evidence_coverage(indices, matches):
    return sum(bool(ids.intersection(indices)) for ids in matches)


def measure(indices, matches):
    hit_rank = next((position for position, index in enumerate(indices, 1)
                     if any(index in ids for ids in matches)), None)
    return int(hit_rank is not None), evidence_coverage(indices, matches) / len(matches), (
        1 / hit_rank if hit_rank else 0
    )


def evaluate(args):
    docs, cases = load_data(args.strategy, args.chunk_size, args.overlap)
    if args.question:
        cases = [case for case in cases if case["id"] == args.question]
        if not cases:
            raise SystemExit(f"找不到题目 {args.question}，请查看 retrieval_eval/questions.json")
    bm25 = BM25Okapi([tokenize(doc.page_content) for doc in docs])

    if args.qianwen:
        from config import Config
        if not Config.QIANWEN_API_KEY:
            raise SystemExit("--qianwen 需要在项目 .env 中设置 QIANWEN_API_KEY")
        from knowledge_base import QianwenEmbeddings, QianwenReranker

        embedder = QianwenEmbeddings()
        reranker = QianwenReranker()
        vectors = [dict(enumerate(v)) for v in embedder.embed_documents(
            [doc.page_content for doc in docs])]
    else:
        vectors = [features(doc.page_content) for doc in docs]

    scores = defaultdict(list)
    times = defaultdict(list)
    without_evidence = Counter()
    print(f"后端：{'千问 Embedding + Reranker' if args.qianwen else '离线字符向量 + 双字组重排'}"
          f" | 切分：{args.strategy} | {len(docs)} 块 | {len(cases)} 题")

    for case in cases:
        query = case["question"]
        matches = [
            {i for i, doc in enumerate(docs) if doc.metadata["source"] == item["source"]
             and item["quote"] in doc.page_content}
            for item in case["evidence"]
        ]

        start = perf_counter()
        bm25_ids = rank(bm25.get_scores(tokenize(query)), args.candidates)
        bm25_time = perf_counter() - start

        start = perf_counter()
        query_vector = (dict(enumerate(embedder.embed_query(query)))
                        if args.qianwen else features(query))
        vector_ids = rank([cosine(query_vector, vec) for vec in vectors], args.candidates)
        vector_time = perf_counter() - start

        start = perf_counter()
        fused = fuse_rrf(vector_ids, bm25_ids, args.candidates)
        hybrid_time = bm25_time + vector_time + (perf_counter() - start)

        start = perf_counter()
        if args.qianwen:
            selected = reranker.rerank_documents(query, [docs[i] for i in fused], top_k=args.k)
            index_by_object = {id(docs[i]): i for i in fused}
            reranked = [index_by_object[id(doc)] for doc in selected]
        else:
            reranked = offline_rerank(query, fused, docs)
        rerank_time = hybrid_time + (perf_counter() - start)

        results = dict(zip(METHODS, (bm25_ids, vector_ids, fused, reranked)))
        for method, elapsed in zip(METHODS, (bm25_time, vector_time, hybrid_time, rerank_time)):
            top = results[method][:args.k]
            times[method].append(elapsed)
            if matches:
                scores[method].append(measure(top, matches))
            else:
                without_evidence[method] += bool(top)

        show_details = args.verbose or bool(args.question)
        missing_evidence = bool(matches) and any(
            scores[method][-1][1] < 1 for method in METHODS
        )
        if show_details or missing_evidence:
            print(f"\n{case['id']} [{case['category']}] {query}")
        if matches and (show_details or missing_evidence):
            covered = evidence_coverage(fused, matches)
            final_covered = evidence_coverage(reranked[:args.k], matches)
            counts = "  ".join(f"{method}={evidence_coverage(ids[:args.k], matches)}"
                               for method, ids in results.items())
            print(f"  Top {args.k} 覆盖（共 {len(matches)} 条）：{counts}")
            print(f"  RRF 候选覆盖 {covered}/{len(matches)} → 重排后 {final_covered}/{len(matches)}")
            for item, ids in zip(case["evidence"], matches):
                candidate_ranks = [rank for rank, i in enumerate(fused, 1) if i in ids]
                final_ranks = [rank for rank, i in enumerate(reranked[:args.k], 1) if i in ids]
                status = ("切分后无完整证据" if not ids else
                          f"候选排名 {candidate_ranks or '无'}，重排后排名 {final_ranks or '无'}")
                print(f"  {item['source']}「{item['quote']}」：{status}")
        if show_details:
            if not matches:
                print("  本题无标准证据，下面只展示检索返回了什么。")
            for method, ids in results.items():
                print(f"  {method} Top {args.k}")
                for position, index in enumerate(ids[:args.k], start=1):
                    doc = docs[index]
                    print(f"    {position}. {doc.metadata['source']}#{index} {doc.page_content!r}")

    print(f"\n{'方法':<14} Hit@{args.k:<4} Recall@{args.k:<4} MRR@{args.k:<4} 平均检索耗时(ms)")
    for method in METHODS:
        metrics = [f"{mean(values):.3f}" for values in zip(*scores[method])]
        hit, recall, mrr = metrics or ("—", "—", "—")
        print(f"{method:<14} {hit:<9} {recall:<11} {mrr:<8} {mean(times[method])*1000:.2f}")

    no_answer_count = sum(not case["evidence"] for case in cases)
    print(f"无答案题（{no_answer_count} 道）仍返回候选的题数："
          + "  ".join(f"{method}={without_evidence[method]}" for method in METHODS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument("--strategy", choices=("markdown", "recursive"), default="markdown")
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--overlap", type=int, default=0)
    parser.add_argument("--verbose", action="store_true", help="显示各路返回的片段正文")
    parser.add_argument("--question", metavar="ID", help="只跑一道题并展示排名，例如 q02")
    parser.add_argument("--qianwen", action="store_true", help="使用项目中的千问 Embedding 和 Reranker")
    args = parser.parse_args()
    if not (1 <= args.k <= args.candidates):
        parser.error("需要满足 1 <= k <= candidates")
    if not (0 <= args.overlap < args.chunk_size):
        parser.error("需要满足 0 <= overlap < chunk-size")
    evaluate(args)


if __name__ == "__main__":
    main()
