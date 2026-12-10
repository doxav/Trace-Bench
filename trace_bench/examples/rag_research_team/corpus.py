"""The three corpora of the RAG mini-project, their search tools, and the data fetch.

The corpora are those of the course kit (``vincentmartin/tp-rag-student-version``):

* ``articles``   - 10 arXiv surveys (PDF, one passage per page chunk);
* ``patents``    - 25 European patents (title, description, claims);
* ``references`` - the bibliographies of 9 of those surveys, with how many
  times each survey cites each entry.

The data is not vendored. :func:`ensure_data` uses, in order, an explicit
``data_dir``, the ``TRACE_BENCH_RAG_DATA`` environment variable, or a cached
shallow clone of the kit pinned to :data:`KIT_COMMIT`. Parsed corpora are cached
as JSON next to the data, so PDF extraction runs once.

Retrieval is BM25 (pure Python, deterministic), so every run, offline or not,
sees the same passages. The kit used embeddings; BM25 keeps the task
dependency-free and makes retrieval a fixed, inspectable part of the benchmark.
"""
from __future__ import annotations

import html
import json
import math
import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

KIT_REPO = "https://github.com/vincentmartin/tp-rag-student-version"
KIT_COMMIT = "ecdac90d318e62cb0356ac89b84f3840ffafb794"
CACHE_VERSION = 1

# Short, stable ids for the 10 surveys (citations stay readable: [article:marl, p. 3]).
ARTICLE_IDS = {
    "smart grid": "smart_grid",
    "blood pressure": "blood_pressure",
    "algebraic dilatations": "algebraic_dilatations",
    "quantum states": "quantum_states",
    "complex qa": "complex_qa",
    "container stowage": "container_stowage",
    "inflation targeting": "inflation_targeting",
    "multi-agent reinforcement": "marl",
    "railway communications": "ris_railway",
    "fisheries": "fisheries",
}

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were which with "
    "what how does do did their there these those who whom whose why when where also any both each".split()
)


def tokenize(text: str) -> List[str]:
    return [w for w in _WORD.findall(str(text).lower()) if w not in _STOP]


def article_id(name: str) -> Optional[str]:
    norm = re.sub(r"[^a-z0-9]+", " ", name.lower().replace("&", "and")).strip()
    for key, short in ARTICLE_IDS.items():
        if all(part in norm for part in re.sub(r"[^a-z0-9]+", " ", key).split()):
            return short
    return None


# ---------------------------------------------------------------------------
# Data location
# ---------------------------------------------------------------------------

def _default_cache() -> Path:
    root = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(root) / "trace_bench" / "tp-rag-student-version" / KIT_COMMIT[:12]


def ensure_data(data_dir: Optional[str] = None, *, download: bool = True) -> Path:
    """Directory holding ``arxiv/``, ``patents/`` and ``latex/``.

    Looks in ``data_dir``, ``TRACE_BENCH_RAG_DATA``, then a cache; otherwise
    fetches the kit at ``KIT_COMMIT`` (about 100 MB; ``TRACE_BENCH_RAG_DOWNLOAD=0``
    forbids it). Raises ``FileNotFoundError`` with the fix when the data cannot
    be found or fetched.
    """
    candidates = [data_dir, os.environ.get("TRACE_BENCH_RAG_DATA")]
    for cand in candidates:
        if cand:
            p = Path(cand).expanduser()
            p = p / "data" if (p / "data" / "patents").is_dir() else p
            if (p / "patents").is_dir():
                return p
            raise FileNotFoundError(f"{p} has no patents/ folder (expected the kit's data/ directory)")
    repo = _default_cache()
    if (repo / "data" / "patents").is_dir():
        return repo / "data"
    if not download or os.environ.get("TRACE_BENCH_RAG_DOWNLOAD", "1") == "0":
        raise FileNotFoundError(f"RAG corpus not found in {repo}; set data_dir or TRACE_BENCH_RAG_DATA "
                                "(or allow the download: TRACE_BENCH_RAG_DOWNLOAD=1)")
    repo.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")
    try:
        for cmd in (["git", "init", "-q"], ["git", "remote", "add", "origin", KIT_REPO],
                    ["git", "fetch", "-q", "--depth", "1", "origin", KIT_COMMIT],
                    ["git", "checkout", "-q", "FETCH_HEAD"]):
            res = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True, timeout=600)
            if res.returncode != 0 and not (cmd[1] == "remote" and "exists" in res.stderr):
                raise RuntimeError(res.stderr.strip() or f"{' '.join(cmd)} failed")
    except Exception as exc:
        raise FileNotFoundError(
            f"could not fetch the RAG corpus from {KIT_REPO} ({exc}); "
            "clone it yourself and set data_dir or TRACE_BENCH_RAG_DATA"
        ) from exc
    return repo / "data"


# ---------------------------------------------------------------------------
# Parsing (adapted from the kit's mini-project notebook)
# ---------------------------------------------------------------------------

def _chunk(text: str, size: int = 900, overlap: int = 150) -> List[str]:
    words, chunks, cur = text.split(), [], []
    for w in words:
        if cur and len(" ".join(cur + [w])) > size:
            chunks.append(" ".join(cur))
            while cur and len(" ".join(cur)) > overlap:
                cur.pop(0)
        cur.append(w)
    return chunks + ([" ".join(cur)] if cur else [])


def _strip_tags(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()


def _load_articles(data: Path) -> List[dict]:
    from pypdf import PdfReader  # optional dependency: only needed once (result cached)

    passages = []
    for path in sorted((data / "arxiv").glob("*.pdf")):
        aid = article_id(path.stem) or path.stem
        for number, page in enumerate(PdfReader(str(path)).pages, start=1):
            text = re.sub(r"(\w)-\n(\w)", r"\1\2", page.extract_text() or "")
            text = re.sub(r"\s+", " ", text).strip()
            for i, chunk in enumerate(_chunk(text)):
                passages.append({"id": f"{aid}-p{number}-{i}", "source": aid, "page": number,
                                 "title": path.stem.replace("_", " "), "text": chunk})
    return passages


def _load_patents(data: Path) -> List[dict]:
    patents = []
    for path in sorted((data / "patents").glob("*.txt")):
        pat = {"id": None, "date": None, "title": path.stem, "description": "", "claims": []}
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) < 8:
                continue
            _, number, _, date, _, kind, _, text = parts[:8]
            pat["id"], pat["date"] = f"EP{number}", date
            if kind == "TITLE":
                pat["title"] = text.strip()
            elif kind == "DESCR":
                pat["description"] += _strip_tags(text)
            elif kind == "CLAIM":
                pat["claims"] += [_strip_tags(c) for c in re.findall(r"<claim-text>(.*?)</claim>", text, re.DOTALL)]
        if pat["id"]:
            patents.append(pat)
    return patents


def _bib_field(body: str, name: str) -> str:
    m = re.search(rf"\b{name}\s*=\s*[{{\"](.+?)[}}\"]\s*,?\s*\n", body + "\n", re.IGNORECASE | re.DOTALL)
    if not m:
        return ""
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", m.group(1))
    return re.sub(r"\s+", " ", re.sub(r"[{}~\\$]", " ", text)).strip()


def _load_references(data: Path) -> List[dict]:
    refs = []
    for bib in sorted((data / "latex").glob("*.bib")):
        aid = article_id(bib.stem)
        tex = bib.with_suffix(".tex")
        tex_text = tex.read_text(encoding="utf-8", errors="ignore") if tex.exists() else ""
        cited = Counter(k.strip() for keys in re.findall(r"\\\w*cite\w*\*?(?:\[[^\]]*\])*\{([^}]*)\}", tex_text)
                        for k in keys.split(","))
        text = bib.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r"^[ \t]*@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)(?=^[ \t]*@\w+\s*\{|\Z)", text, re.M | re.S):
            kind, key, body = m.groups()
            if kind.lower() in {"string", "comment", "preamble"}:
                continue
            year = _bib_field(body, "year") or next(iter(re.findall(r"\b(19\d\d|20\d\d)\b", body)[-1:]), "")
            refs.append({"article": aid, "key": key, "title": _bib_field(body, "title"),
                         "author": _bib_field(body, "author"),
                         "year": int(year[:4]) if year[:4].isdigit() else None, "cited": cited.get(key, 0)})
    return refs


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------

@dataclass
class BM25:
    docs: List[List[str]]
    k1: float = 1.5
    b: float = 0.75
    _df: Counter = field(default_factory=Counter, init=False, repr=False)

    def __post_init__(self) -> None:
        for d in self.docs:
            self._df.update(set(d))
        self._len = [len(d) for d in self.docs]
        self._avg = (sum(self._len) / len(self._len)) if self.docs else 0.0
        self._tf = [Counter(d) for d in self.docs]
        n = len(self.docs)
        self._idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in self._df.items()}

    def scores(self, query: Iterable[str]) -> List[float]:
        q = list(query)
        out = []
        for tf, ln in zip(self._tf, self._len):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self._idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / (self._avg or 1)))
            out.append(s)
        return out

    def top(self, query: str, k: int, allowed: Optional[List[int]] = None) -> List[int]:
        sc = self.scores(tokenize(query))
        idx = allowed if allowed is not None else range(len(sc))
        ranked = sorted((i for i in idx if sc[i] > 0), key=lambda i: (-sc[i], i))
        return ranked[:k]


# ---------------------------------------------------------------------------
# Corpus + tools
# ---------------------------------------------------------------------------

class Corpus:
    """Parsed corpora with BM25 indexes and the specialists' tools.

    Every tool returns passages as dicts with a ready-to-use ``cite`` tag, so a
    writer can only cite what a specialist actually retrieved.

    Read-only once built: copies of an agent (trainers deep-copy candidates)
    share one corpus instead of copying megabytes of text and indexes.
    """

    def __deepcopy__(self, memo: dict) -> "Corpus":
        return self

    def __copy__(self) -> "Corpus":
        return self

    def __init__(self, articles: List[dict], patents: List[dict], references: List[dict]) -> None:
        self.articles, self.patents, self.references = articles, patents, references
        self.patent_by_id = {p["id"]: p for p in patents}
        self.patent_passages = []
        for p in patents:
            for i, chunk in enumerate(_chunk(p["description"])[:6]):
                self.patent_passages.append({"source": p["id"], "part": "description", "n": i, "text": chunk})
            for n, claim in enumerate(p["claims"][:5], start=1):
                self.patent_passages.append({"source": p["id"], "part": "claim", "n": n, "text": claim[:900]})
        self._a = BM25([tokenize(f"{a['title']} {a['text']}") for a in articles])
        self._p = BM25([tokenize(f"{self.patent_by_id[x['source']]['title']} {x['text']}") for x in self.patent_passages])
        self._r = BM25([tokenize(f"{r['title']} {r['author']} {r['key']}") for r in references])

    # -- citation ids --------------------------------------------------------
    @property
    def article_ids(self) -> List[str]:
        return sorted({a["source"] for a in self.articles})

    def valid_citation(self, kind: str, ident: str) -> bool:
        ident = ident.strip()
        if kind == "patent":
            return ident.replace(" ", "").upper() in self.patent_by_id
        if kind == "article":
            return ident.split(",")[0].strip() in self.article_ids
        if kind == "ref":
            art, _, key = ident.partition("/")
            return any(r["article"] == art.strip() and r["key"] == key.strip() for r in self.references)
        return False

    def document_text(self, kind: str, ident: str) -> str:
        """Full text of one cited document (for checks and for reading notes against sources)."""
        ident = ident.strip()
        if kind == "patent":
            p = self.patent_by_id.get(ident.replace(" ", "").upper())
            return "" if p is None else " ".join([p["id"], p["title"], p["description"], *p["claims"]])
        if kind == "article":
            aid = ident.split(",")[0].strip()
            return " ".join(a["text"] for a in self.articles if a["source"] == aid)
        if kind == "ref":
            art, _, key = ident.partition("/")
            for r in self.references:
                if r["article"] == art.strip() and r["key"] == key.strip():
                    return f"{r['title']} {r['author']} {r['key']} cited {r['cited']} times"
        return ""

    # -- tools ---------------------------------------------------------------
    def search_articles(self, query: str, k: int = 3) -> List[dict]:
        """BM25 over page chunks; first-page chunks (title, abstract) get a 1.3 prior."""
        sc = self._a.scores(tokenize(query))
        ranked = sorted((i for i in range(len(sc)) if sc[i] > 0),
                        key=lambda i: (-sc[i] * (1.3 if self.articles[i]["page"] == 1 else 1.0), i))[:k]
        return [{"corpus": "articles", "cite": f"[article:{a['source']}, p. {a['page']}]", "source": a["source"],
                 "text": a["text"]} for a in (self.articles[i] for i in ranked)]

    def search_patents(self, query: str, k: int = 3) -> List[dict]:
        out, seen = [], set()
        for i in self._p.top(query, 4 * k):
            x = self.patent_passages[i]
            if x["source"] in seen:
                continue
            seen.add(x["source"])
            pat = self.patent_by_id[x["source"]]
            out.append({"corpus": "patents", "cite": f"[patent:{pat['id']}]", "source": pat["id"],
                        "text": f"{pat['title']} ({pat['date']}). {x['part'].capitalize()}: {x['text']}"})
            if len(out) == k:
                break
        return out

    def search_references(self, query: str, k: int = 3) -> List[dict]:
        out = []
        for i in self._r.top(query, k):
            r = self.references[i]
            out.append({"corpus": "references", "cite": f"[ref:{r['article']}/{r['key']}]", "source": f"{r['article']}/{r['key']}",
                        "text": f"{r['title']} ({r['author'][:80] or 'unknown authors'}, {r['year'] or 'n.d.'}), "
                                f"cited {r['cited']} times by the {r['article']} survey."})
        return out

    def most_cited(self, article: str, k: int = 3) -> List[dict]:
        aid = article_id(article) or article
        rows = sorted((r for r in self.references if r["article"] == aid), key=lambda r: (-r["cited"], r["key"]))[:k]
        return [{"corpus": "references", "cite": f"[ref:{r['article']}/{r['key']}]", "source": f"{r['article']}/{r['key']}",
                 "text": f"{r['title']} ({r['author'][:80] or 'unknown authors'}, {r['year'] or 'n.d.'}), "
                         f"cited {r['cited']} times by the {r['article']} survey (rank {n} in that survey)."}
                for n, r in enumerate(rows, start=1)]

    def search(self, corpus: str, query: str, k: int = 3) -> List[dict]:
        tool = {"articles": self.search_articles, "patents": self.search_patents,
                "references": self.search_references}.get(corpus)
        if tool is None:
            raise ValueError(f"unknown corpus {corpus!r}")
        return tool(query, k)


_CORPUS_CACHE: Dict[str, Corpus] = {}


def load_corpus(data_dir: Optional[str] = None, *, download: bool = True) -> Corpus:
    """Parse (once per process, and once on disk) and index the three corpora."""
    data = ensure_data(data_dir, download=download)
    key = str(data.resolve())
    if key in _CORPUS_CACHE:
        return _CORPUS_CACHE[key]
    cache = data.parent / f".trace_bench_corpus_v{CACHE_VERSION}.json"
    parsed = None
    if cache.exists():
        try:
            parsed = json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            parsed = None
    if parsed is None:
        parsed = {"articles": _load_articles(data), "patents": _load_patents(data),
                  "references": _load_references(data)}
        try:
            cache.write_text(json.dumps(parsed), encoding="utf-8")
        except OSError:
            pass
    corpus = Corpus(parsed["articles"], parsed["patents"], parsed["references"])
    _CORPUS_CACHE[key] = corpus
    return corpus
