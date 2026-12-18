#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chinese Wikipedia / local KB retrieval and BGE-M3 passage reranking for Weibo semantic enhancement."""
import html
import json
import os
import re
import time
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import numpy as np
import requests
import torch
from sentence_transformers import SentenceTransformer

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@[\w\-\u4e00-\u9fff]+")
_SPACE_RE = re.compile(r"\s+")


def clean_post(text: str) -> str:
    text = html.unescape(str(text)).replace("\\n", " ")
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text.replace("#", " ")).strip()


def split_into_passages(text: str, max_chars: int = 300, overlap: int = 60) -> list[str]:
    """Character-based sliding window suitable for Chinese text without whitespace tokenization."""
    text = _SPACE_RE.sub(" ", (text or "")).strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    step = max(1, max_chars - overlap)
    return [
        text[i:i + max_chars].strip()
        for i in range(0, len(text), step)
        if text[i:i + max_chars].strip()
    ]


class JsonlCache:
    def __init__(self, path: Optional[str]):
        self.path = path
        self.data: dict[str, list] = {}
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as handle:
                    for line in handle:
                        try:
                            record = json.loads(line)
                            self.data[record["k"]] = record["v"]
                        except (ValueError, KeyError):
                            continue

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, value) -> None:
        self.data[key] = value
        if self.path:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n")


class WikipediaSearch:
    def __init__(self, lang="zh", n_results=5, sleep=0.2, user_agent="FakeNewsRAG/0.2 (research)"):
        self.lang = lang
        self.api = f"https://{lang}.wikipedia.org/w/api.php"
        self.n_results = n_results
        self.sleep = sleep
        self.headers = {"User-Agent": user_agent}

    def search(self, query: str) -> Optional[list[dict]]:
        query = query.strip()[:120]
        if not query:
            return []
        params = {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": self.n_results,
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "exlimit": "max",
        }
        for attempt in range(3):
            try:
                time.sleep(self.sleep)
                response = requests.get(self.api, params=params, headers=self.headers, timeout=20)
                response.raise_for_status()
                pages = response.json().get("query", {}).get("pages", [])
                pages.sort(key=lambda page: page.get("index", 0))
                return [
                    {
                        "title": page.get("title", ""),
                        "text": (page.get("extract") or "").strip(),
                        "url": f"https://{self.lang}.wikipedia.org/wiki/{quote(page.get('title', '').replace(' ', '_'))}",
                    }
                    for page in pages
                    if page.get("extract")
                ]
            except Exception:
                if attempt == 2:
                    return None
                time.sleep(2 ** attempt)
        return None


class WeiboBGERetriever:
    # BAAI/bge-m3 does not require a query instruction prefix
    QUERY_INSTRUCTION = ""

    def __init__(
        self,
        bge_model="BAAI/bge-m3",
        device=None,
        n_docs=5,
        passage_chars=300,
        passage_overlap=60,
        top_k=4,
        max_per_title=2,
        cache_path="rag_cache/weibo_wikipedia_search_cache.jsonl",
        wiki_lang="zh",
    ):
        self.search = WikipediaSearch(lang=wiki_lang, n_results=n_docs)
        self.cache = JsonlCache(cache_path)
        self.passage_chars = passage_chars
        self.passage_overlap = passage_overlap
        self.top_k = top_k
        self.max_per_title = max_per_title
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = SentenceTransformer(bge_model, device=device)
        self.encoder.max_seq_length = 512
        if device.startswith("cuda"):
            self.encoder.half()

    def retrieve(self, search_query: str, rank_query: str) -> list[dict]:
        search_query = search_query.strip()
        rank_query = rank_query.strip()
        if not search_query or not rank_query:
            return []
        key = f"zhwiki||{search_query}"
        docs = self.cache.get(key)
        if docs is None:
            docs = self.search.search(search_query)
            if docs is None:
                docs = []
            self.cache.put(key, docs)
        passages = [
            {"title": doc["title"], "url": doc["url"], "text": chunk}
            for doc in docs
            for chunk in split_into_passages(doc["text"], self.passage_chars, self.passage_overlap)
        ]
        if not passages:
            return []
        query_vec = self.encoder.encode(
            [self.QUERY_INSTRUCTION + rank_query[:1000]],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        passage_vecs = self.encoder.encode(
            [f"{p['title']}: {p['text']}" for p in passages],
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        scores = passage_vecs @ query_vec
        selected, per_title = [], {}
        for idx in np.argsort(-scores):
            title = passages[idx]["title"]
            if per_title.get(title, 0) >= self.max_per_title:
                continue
            per_title[title] = per_title.get(title, 0) + 1
            selected.append({**passages[idx], "score": float(scores[idx])})
            if len(selected) == self.top_k:
                break
        return selected