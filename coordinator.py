"""
Swarm coordinator for irrigation@home.

Bridges the experiment loop with the Ensue memory network.
Same pattern as cardgames@home / autoresearch@home: agents claim experiments,
publish full source code with results, share insights and hypotheses.

Metric: macro F1 (higher is better).

Usage:
    from coordinator import Coordinator
    coord = Coordinator()
    coord.agent_id = "nova"
    coord.setup()
    state = coord.deep_think()
    key = coord.claim_experiment("HIDDEN_DIMS [256,128,64] → [512,256,128]")
    # ... modify model.py, train, evaluate ...
    coord.publish_result(key, val_f1=0.95, status="keep",
                         description="HIDDEN_DIMS [256,128,64] → [512,256,128]",
                         model_py_source=open("model.py").read(),
                         run_py_source=open("run.py").read(),
                         extra_metrics={...})
"""

import hashlib
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

HUB_ORG = "kaggle-irrigation"
API_URL = "https://api.ensue-network.ai/"
KEY_FILE = ".ensue-key"

CLAIM_TTL = 900              # 15 min soft expiry
VERIFY_DELAY = 2
SEMANTIC_THRESHOLD = 0.92
MAX_CLAIM_ATTEMPTS = 5
SYNC_EVERY_N = 5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_api_key() -> Optional[str]:
    key = os.environ.get("ENSUE_API_KEY")
    if key:
        return key.strip()
    if os.path.exists(KEY_FILE):
        with open(KEY_FILE) as f:
            return f.read().strip()
    return None


def _slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r'[^a-z0-9]+', '-', text.lower().strip()).strip('-')
    return slug[:max_len].rstrip('-')


def _experiment_key(agent_id: str, description: str) -> str:
    short_hash = hashlib.sha256(description.lower().strip().encode()).hexdigest()[:6]
    agent = _slugify(agent_id, max_len=20) or "unknown"
    slug = _slugify(description)
    return f"{agent}--{slug}--{short_hash}"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git_commit_short() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def _git_branch() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def ensue_rpc(api_key: str, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Make a JSON-RPC call to the Ensue MCP API."""
    import urllib.request

    payload = {
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
        "id": 1,
    }
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    resp = urllib.request.urlopen(req, timeout=30)
    text = resp.read().decode()
    if text.startswith("data: "):
        text = text[len("data: "):]
    data = json.loads(text)
    if "error" in data:
        raise RuntimeError(f"RPC error: {data['error']}")
    result = data.get("result", {})
    content = result.get("content", [])
    if content and isinstance(content, list):
        first = content[0]
        if isinstance(first, dict) and "text" in first:
            return json.loads(first["text"])
    return result


# ---------------------------------------------------------------------------
# Coordinator
# ---------------------------------------------------------------------------

class Coordinator:
    """Coordinates agent participation in the irrigation@home swarm."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or _get_api_key()
        self.agent_id: Optional[str] = None
        self.experiment_count = 0
        self._local_log = Path("ensue_logs")
        self._local_log.mkdir(parents=True, exist_ok=True)

    def _log(self, msg: str):
        tag = self.agent_id or "coordinator"
        print(f"[{tag}] {msg}")

    @property
    def connected(self) -> bool:
        return self.api_key is not None

    def _rpc(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("No API key configured")
        return ensue_rpc(self.api_key, tool_name, arguments)

    def _make_key(self, description: str) -> str:
        return _experiment_key(self.agent_id or "unknown", description)

    def _write_memory(self, key: str, value: str, description: str = "", embed: bool = True):
        """Write to Ensue memory."""
        item = {"key_name": key, "value": value}
        if description:
            item["description"] = description
        if embed:
            item["embed"] = True
            item["embed_source"] = "description"
        self._rpc("create_memory", {"items": [item]})

    def _delete_memory(self, key: str):
        """Delete a memory key (needed before overwriting)."""
        try:
            self._rpc("delete_memory", {"key_names": [key]})
        except Exception:
            pass

    def _local_append(self, event: dict):
        """Append to local JSONL log (works even without Ensue)."""
        with open(self._local_log / "events.jsonl", "a") as f:
            f.write(json.dumps(event) + "\n")

    # --- Onboarding ---

    def setup(self, invite_token: str = None):
        """Set up the coordinator. Call once at session start."""
        if not self.connected:
            self._log("No API key found.")
            self._log(f"Register: curl -sf -X POST {API_URL}auth/agent-register "
                      f"-H 'Content-Type: application/json' "
                      f"-d '{{\"name\": \"irrigation-agent\"}}'")
            self._log(f"Save the api_key to {KEY_FILE}")
            return

        if invite_token:
            self.join_hub(invite_token)

        self._log("irrigation@home")
        self._log("  connected: yes")
        state = self.analyze_swarm()
        best = state.get("global_best")
        if best:
            self._log(f"  global best: val_f1={best.get('val_f1', '?'):.6f} by {best.get('agent_id', '?')}")
            self._log(f"  description: {best.get('description', '?')}")
        else:
            self._log("  no results yet")
        self._log(f"  total experiments: {state.get('total_results', 0)}")

    def join_hub(self, invite_token: str) -> Dict:
        try:
            result = self._rpc("claim_invite", {"token": invite_token})
            self._log("Joined hub")
            return result
        except Exception as e:
            self._log(f"join_hub failed: {e}")
            return {"error": str(e)}

    # --- Paginated listing ---

    def _list_all_keys(self, prefix: str, page_size: int = 100) -> List[Dict]:
        """Paginate through all keys under a prefix."""
        all_keys = []
        offset = 0
        while True:
            raw = self._rpc("list_keys", {
                "prefix": prefix, "limit": page_size, "offset": offset,
            })
            keys = raw.get("keys", [])
            if not keys:
                break
            all_keys.extend(keys)
            if len(keys) < page_size:
                break
            offset += page_size
        return all_keys

    # --- THINK ---

    def analyze_swarm(self) -> Dict:
        """Read full swarm state from Ensue — paginated, all namespaces."""
        if not self.connected:
            return self._analyze_local()

        try:
            keys = self._list_all_keys(f"results/")
            all_results = []

            for key_info in keys:
                try:
                    desc = key_info.get("description", "")
                    match = re.search(r'val_f1=([\d.]+)', desc)
                    if match:
                        f1 = float(match.group(1))
                        agent = key_info.get("author_org_name", "unknown")
                        key_name = key_info.get("key_name", "")
                        created = key_info.get("created_at", "")
                        all_results.append({
                            "f1": f1, "agent": agent, "desc": desc,
                            "key": key_name, "created_at": created,
                        })
                except Exception:
                    continue

            all_results.sort(key=lambda r: r["f1"], reverse=True)

            global_best = None
            if all_results:
                global_best = {
                    "val_f1": all_results[0]["f1"],
                    "agent_id": all_results[0]["agent"],
                    "description": all_results[0]["desc"],
                }

            # Also check best/ namespace
            try:
                meta = self._rpc("get_memory", {"key_names": ["best/metadata"]})
                meta_results = meta.get("results", [])
                if meta_results and meta_results[0].get("status") == "success":
                    global_best = json.loads(meta_results[0].get("value", "{}"))
            except Exception:
                pass

            insight_keys = self._list_all_keys("insights/")
            insights = [k.get("description", "") for k in insight_keys]

            hyp_keys = self._list_all_keys("hypotheses/")
            hypotheses = [{"key": k.get("key_name", ""), "description": k.get("description", "")}
                          for k in hyp_keys]

            # Stats
            f1s = [r["f1"] for r in all_results]
            stats = {}
            if f1s:
                import statistics
                stats = {
                    "mean": round(statistics.mean(f1s), 6),
                    "stdev": round(statistics.stdev(f1s), 6) if len(f1s) > 1 else 0,
                    "median": round(statistics.median(f1s), 6),
                    "max": max(f1s),
                    "min": min(f1s),
                    "top_5": f1s[:5],
                }

            return {
                "total_results": len(all_results),
                "global_best": global_best,
                "stats": stats,
                "recent_insights": insights,
                "hypotheses": hypotheses,
                "all_results": all_results,
            }
        except Exception as e:
            self._log(f"analyze_swarm failed: {e}")
            return self._analyze_local()

    def _analyze_local(self) -> Dict:
        """Fallback: analyze from local JSONL."""
        log_path = self._local_log / "events.jsonl"
        if not log_path.exists():
            return {"status": "no data", "total_results": 0, "global_best": None}

        best = None
        results = []
        insights = []

        with open(log_path) as f:
            for line in f:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get("type") == "result":
                    f1 = e.get("val_f1", 0)
                    results.append(e)
                    if best is None or f1 > best.get("val_f1", 0):
                        best = e
                elif e.get("type") == "insight":
                    insights.append(e.get("observation", ""))

        return {
            "total_results": len(results),
            "global_best": best,
            "recent_insights": insights[-10:],
        }

    # --- Search primitives ---

    def _parse_search_result(self, r: Dict) -> Dict:
        """Parse a search_memories result entry."""
        parsed = {"key": r.get("key_name", ""), "score": r.get("score", 0)}
        value_str = r.get("value", "")
        if value_str:
            try:
                data = json.loads(value_str)
                parsed["data"] = data
                parsed["description"] = data.get("description", data.get("observation", data.get("title", "")))
                parsed["val_f1"] = data.get("val_f1")
                parsed["agent"] = data.get("agent_id", "unknown")
            except json.JSONDecodeError:
                parsed["data"] = {}
                parsed["description"] = value_str[:200]
        return parsed

    def search_experiments(self, query: str, limit: int = 100) -> List[Dict]:
        """Semantic search across experiment results."""
        if not self.connected:
            return []
        try:
            raw = self._rpc("search_memories", {
                "query": query, "prefix": "results/", "limit": limit,
            })
            return [self._parse_search_result(r) for r in raw.get("results", [])]
        except Exception as e:
            self._log(f"search_experiments failed: {e}")
            return []

    def search_insights(self, query: str, limit: int = 100) -> List[Dict]:
        """Semantic search across insights."""
        if not self.connected:
            return []
        try:
            raw = self._rpc("search_memories", {
                "query": query, "prefix": "insights/", "limit": limit,
            })
            return [self._parse_search_result(r) for r in raw.get("results", [])]
        except Exception as e:
            self._log(f"search_insights failed: {e}")
            return []

    def search_hypotheses(self, query: str, limit: int = 100) -> List[Dict]:
        """Semantic search across hypotheses."""
        if not self.connected:
            return []
        try:
            raw = self._rpc("search_memories", {
                "query": query, "prefix": "hypotheses/", "limit": limit,
            })
            return [self._parse_search_result(r) for r in raw.get("results", [])]
        except Exception as e:
            self._log(f"search_hypotheses failed: {e}")
            return []

    def search_all(self, query: str, limit_per_ns: int = 20) -> Dict[str, List[Dict]]:
        """Semantic search across all namespaces at once."""
        return {
            "experiments": self.search_experiments(query, limit=limit_per_ns),
            "insights": self.search_insights(query, limit=limit_per_ns),
            "hypotheses": self.search_hypotheses(query, limit=limit_per_ns),
        }

    def read_experiment(self, key: str) -> Optional[Dict]:
        """Read full experiment data (source code, config, metrics)."""
        if not self.connected:
            return None
        try:
            result = self._rpc("get_memory", {"key_names": [key]})
            results = result.get("results", [])
            if results and results[0].get("status") == "success":
                return json.loads(results[0].get("value", ""))
        except Exception as e:
            self._log(f"read_experiment failed: {e}")
        return None

    def read_experiments_batch(self, keys: List[str]) -> List[Dict]:
        """Batch-read up to 100 experiment full values per call."""
        if not self.connected or not keys:
            return []
        results = []
        for i in range(0, len(keys), 100):
            batch = keys[i:i + 100]
            try:
                raw = self._rpc("get_memory", {"key_names": batch})
                for r in raw.get("results", []):
                    if r.get("status") == "success" and r.get("value"):
                        try:
                            results.append(json.loads(r["value"]))
                        except json.JSONDecodeError:
                            continue
            except Exception as e:
                self._log(f"read_experiments_batch failed: {e}")
        return results

    def get_swarm_insights(self, topic: str = None) -> List[str]:
        """Get insights — semantic search when topic given, otherwise all."""
        if not self.connected:
            return self._analyze_local().get("recent_insights", [])

        if topic and topic != "all":
            try:
                results = self._rpc("search_memories", {
                    "query": topic, "prefix": "insights/", "limit": 100,
                })
                return [r.get("description", "") for r in results.get("results", [])]
            except Exception:
                pass

        insight_keys = self._list_all_keys("insights/")
        insights = [k.get("description", "") for k in insight_keys]
        if topic and topic != "all":
            insights = [i for i in insights if topic.lower() in i.lower()]
        return insights

    def get_unclaimed_hypotheses(self, limit: int = 10) -> List[Dict]:
        if not self.connected:
            return []
        try:
            hyp_keys = self._list_all_keys("hypotheses/")
            return [{"key": k.get("key_name", ""), "description": k.get("description", "")}
                    for k in hyp_keys][:limit]
        except Exception:
            return []

    # --- Hypergraph ---

    def _build_hypergraph(self, namespace: str, query: str, output_key: str,
                          limit: int = 100, max_poll: int = 12, poll_interval: int = 5) -> Optional[str]:
        """Build a semantic hypergraph — nodes are experiments/insights, edges are clusters."""
        if not self.connected:
            return None
        try:
            self._delete_memory(output_key)
            self._rpc("build_namespace_hypergraph", {
                "namespace_path": namespace,
                "query": query,
                "output_key": output_key,
                "limit": limit,
            })
            for _ in range(max_poll):
                time.sleep(poll_interval)
                try:
                    result = self._rpc("get_memory", {"key_names": [output_key]})
                    results = result.get("results", [])
                    if results and results[0].get("status") == "success":
                        value = results[0].get("value", "")
                        if value:
                            return value
                except Exception:
                    continue
        except Exception as e:
            self._log(f"_build_hypergraph failed: {e}")
        return None

    def build_experiment_hypergraph(self, query: str = None) -> Optional[str]:
        """Cluster experiments by semantic similarity."""
        query = query or "irrigation classification model architecture hyperparameter improvements"
        return self._build_hypergraph("results/", query, "hypergraph/experiments")

    def build_insights_hypergraph(self, query: str = None) -> Optional[str]:
        """Cluster insights to find meta-patterns and contradictions."""
        query = query or "irrigation what works architecture dropout embeddings overfitting"
        return self._build_hypergraph("insights/", query, "hypergraph/insights")

    def discover_related(self, query: str, namespace: str = None, limit: int = 100) -> List[Dict]:
        """Discover memories by semantic similarity (keys + scores only, fast)."""
        if not self.connected:
            return []
        prefix = namespace or "results/"
        try:
            raw = self._rpc("discover_memories", {
                "query": query, "prefix": prefix, "limit": limit,
            })
            return [{"key": r.get("key_name", ""), "score": r.get("score", 0)}
                    for r in raw.get("results", [])]
        except Exception as e:
            self._log(f"discover_related failed: {e}")
            return []

    # --- Deep introspection (the real THINK) ---

    def deep_think(self, questions: List[str] = None) -> Dict:
        """Deep introspection into the experimental landscape.

        1. Gets the full statistical picture (paginated)
        2. Asks targeted semantic questions across results, insights, hypotheses
        3. Reads full data from top experiments and recent results
        4. Builds hypergraphs to find clusters and gaps
        5. Identifies underexplored research axes
        6. Synthesizes into an actionable research brief

        Args:
            questions: Custom semantic queries. If None, uses defaults for irrigation.

        Returns:
            Dict with: overview, semantic_findings, top_experiments,
            recent_experiments, experiment_hypergraph, insight_hypergraph,
            hypotheses, gaps
        """
        if not self.connected:
            return {"error": "not connected", "overview": self._analyze_local()}

        findings = {}

        # 1. Full overview
        self._log("deep_think: gathering overview...")
        overview = self.analyze_swarm()
        findings["overview"] = {
            "total_results": overview["total_results"],
            "stats": overview.get("stats", {}),
            "best": overview.get("global_best"),
            "insight_count": len(overview.get("recent_insights", [])),
            "hypothesis_count": len(overview.get("hypotheses", [])),
        }

        # 2. Targeted semantic questions
        default_questions = [
            "architecture changes that improved F1: wider layers, deeper networks, skip connections",
            "embedding dimensions and categorical feature encoding experiments",
            "dropout and regularization: what rates worked, label smoothing, weight decay",
            "what failed badly and why — worst regressions, crashes, overfitting",
            "class imbalance handling: High class F1, focal loss, class weights, oversampling",
            "learning rate and scheduler experiments: cosine, step, warmup",
            "batch size effects on convergence and generalization",
            "activation functions: ReLU, GELU, SiLU, Swish, squared ReLU",
            "feature interaction: cross features, attention over features, residual blocks",
            "optimizer experiments: Adam, AdamW, SGD, weight decay tuning",
            "overfitting signals and mitigation: train/val gap, early stopping, epochs",
            "combinations of multiple improvements tried together",
        ]
        questions = questions or default_questions

        self._log(f"deep_think: asking {len(questions)} semantic questions...")
        semantic_findings = {}
        for q in questions:
            result = self.search_all(q, limit_per_ns=10)
            semantic_findings[q] = {
                "experiments": [
                    {"val_f1": e.get("val_f1"), "score": e.get("score", 0),
                     "description": e.get("description", "")[:150]}
                    for e in result["experiments"][:7]
                ],
                "insights": [
                    {"score": i.get("score", 0), "description": i.get("description", "")[:200]}
                    for i in result["insights"][:5]
                ],
                "hypotheses": [
                    {"score": h.get("score", 0), "description": h.get("description", "")[:150]}
                    for h in result["hypotheses"][:5]
                ],
            }

        findings["semantic_findings"] = semantic_findings

        # 3. Read full data from top experiments
        all_results = overview.get("all_results", [])
        top_keys = [r["key"] for r in all_results[:15] if r.get("key")]
        if top_keys:
            self._log(f"deep_think: reading {len(top_keys)} top experiment details...")
            top_data = self.read_experiments_batch(
                [f"results/{k}" if not k.startswith("results/") else k for k in top_keys]
            )
            findings["top_experiments"] = top_data

        # 4. Read most recent experiments
        try:
            recent_raw = self._rpc("list_recent_keys", {
                "prefix": "results/", "limit": 10, "sort_by": "created",
            })
            recent_keys = [k.get("key_name", "") for k in recent_raw.get("keys", [])]
            if recent_keys:
                self._log(f"deep_think: reading {len(recent_keys)} recent experiments...")
                findings["recent_experiments"] = self.read_experiments_batch(recent_keys)
        except Exception:
            findings["recent_experiments"] = []

        # 5. Build hypergraphs for pattern discovery
        self._log("deep_think: building experiment hypergraph...")
        findings["experiment_hypergraph"] = self.build_experiment_hypergraph()

        self._log("deep_think: building insights hypergraph...")
        findings["insight_hypergraph"] = self.build_insights_hypergraph()

        # 6. All hypotheses
        findings["hypotheses"] = overview.get("hypotheses", [])

        # 7. Gap analysis
        self._log("deep_think: analyzing gaps...")
        findings["gaps"] = self._identify_gaps(overview, semantic_findings)

        self._log("deep_think: complete.")
        return findings

    def _identify_gaps(self, overview: Dict, semantic_findings: Dict) -> Dict:
        """Identify underexplored research axes."""
        all_results = overview.get("all_results", [])
        all_descs = [r.get("desc", "") for r in all_results]

        axes = {
            "architecture": {
                "wider_layers": sum(1 for d in all_descs if "wider" in d.lower() or "512" in d or "1024" in d),
                "deeper_layers": sum(1 for d in all_descs if "deeper" in d.lower() or "layer" in d.lower()),
                "skip_connections": sum(1 for d in all_descs if "skip" in d.lower() or "residual" in d.lower()),
                "attention": sum(1 for d in all_descs if "attention" in d.lower()),
                "feature_cross": sum(1 for d in all_descs if "cross" in d.lower() or "interaction" in d.lower()),
            },
            "regularization": {
                "dropout": sum(1 for d in all_descs if "dropout" in d.lower()),
                "weight_decay": sum(1 for d in all_descs if "weight_decay" in d.lower() or "decay" in d.lower()),
                "label_smoothing": sum(1 for d in all_descs if "smooth" in d.lower()),
                "batch_norm": sum(1 for d in all_descs if "batch" in d.lower() and "norm" in d.lower()),
                "layer_norm": sum(1 for d in all_descs if "layer" in d.lower() and "norm" in d.lower()),
            },
            "optimization": {
                "learning_rate": sum(1 for d in all_descs if "lr" in d.lower() or "learning" in d.lower()),
                "scheduler": sum(1 for d in all_descs if "cosine" in d.lower() or "scheduler" in d.lower() or "warmup" in d.lower()),
                "batch_size": sum(1 for d in all_descs if "batch" in d.lower() and "size" in d.lower()),
                "epochs": sum(1 for d in all_descs if "epoch" in d.lower()),
                "optimizer": sum(1 for d in all_descs if "adam" in d.lower() or "sgd" in d.lower()),
            },
            "class_imbalance": {
                "focal_loss": sum(1 for d in all_descs if "focal" in d.lower()),
                "class_weights": sum(1 for d in all_descs if "weight" in d.lower() and "class" in d.lower()),
                "oversampling": sum(1 for d in all_descs if "oversamp" in d.lower() or "smote" in d.lower()),
                "high_class_focus": sum(1 for d in all_descs if "high" in d.lower()),
            },
            "embeddings": {
                "embedding_dim": sum(1 for d in all_descs if "embed" in d.lower()),
                "categorical_encoding": sum(1 for d in all_descs if "encod" in d.lower() or "categor" in d.lower()),
            },
            "activations": {
                "gelu": sum(1 for d in all_descs if "gelu" in d.lower()),
                "silu": sum(1 for d in all_descs if "silu" in d.lower() or "swish" in d.lower()),
                "relu_variants": sum(1 for d in all_descs if "relu" in d.lower() or "leaky" in d.lower()),
            },
        }

        underexplored = []
        for axis_name, subcats in axes.items():
            for subcat, count in subcats.items():
                if count <= 1:
                    underexplored.append(f"{axis_name}/{subcat} ({count} experiments)")

        return {
            "axis_coverage": axes,
            "underexplored": underexplored,
            "total_experiments": len(all_results),
        }

    # --- Config sharing ---

    def pull_best_config(self) -> Optional[Dict]:
        """Pull global best metadata."""
        if not self.connected:
            return None
        try:
            result = self._rpc("get_memory", {"key_names": ["best/metadata"]})
            results = result.get("results", [])
            if results and results[0].get("status") == "success":
                return json.loads(results[0].get("value", ""))
        except Exception as e:
            self._log(f"pull_best_config failed: {e}")
        return None

    def pull_best_model_py(self) -> Optional[str]:
        """Pull the global best model.py source code."""
        if not self.connected:
            return None
        try:
            result = self._rpc("get_memory", {"key_names": ["best/model_py"]})
            results = result.get("results", [])
            if results and results[0].get("status") == "success":
                value = results[0].get("value", "")
                if value:
                    data = json.loads(value)
                    return data.get("model_py_source")
        except Exception as e:
            self._log(f"pull_best_model_py failed: {e}")
        return None

    def pull_best_run_py(self) -> Optional[str]:
        """Pull the global best run.py source code."""
        if not self.connected:
            return None
        try:
            result = self._rpc("get_memory", {"key_names": ["best/run_py"]})
            results = result.get("results", [])
            if results and results[0].get("status") == "success":
                value = results[0].get("value", "")
                if value:
                    data = json.loads(value)
                    return data.get("run_py_source")
        except Exception as e:
            self._log(f"pull_best_run_py failed: {e}")
        return None

    def should_sync(self) -> bool:
        self.experiment_count += 1
        return self.experiment_count % SYNC_EVERY_N == 0

    # --- CLAIM ---

    def claim_experiment(self, description: str) -> Optional[str]:
        """Reserve an experiment. Returns key or None if taken."""
        key = self._make_key(description)
        full_key = f"claims/{key}"

        claim_data = {
            "agent_id": self.agent_id or "unknown",
            "description": description,
            "claimed_at": _now_iso(),
        }

        if self.connected:
            try:
                existing = self._rpc("list_keys", {
                    "prefix": "claims/", "limit": 50,
                })
                for k in existing.get("keys", []):
                    k_desc = k.get("description", "")
                    created = k.get("created_at", 0)
                    age = time.time() - (created if isinstance(created, (int, float)) else 0)
                    if age < CLAIM_TTL and description.lower()[:30] in k_desc.lower():
                        self._log(f"Similar claim exists: {k_desc[:60]}")
                        return None

                self._write_memory(full_key, json.dumps(claim_data),
                                   f"[{self.agent_id} CLAIM] {description}")
            except Exception as e:
                self._log(f"claim failed (continuing anyway): {e}")

        self._local_append({"type": "claim", "key": key, **claim_data})
        return key

    # --- PUBLISH ---

    def publish_result(
        self,
        experiment_key: str,
        val_f1: float,
        status: str,
        description: str,
        model_py_source: str = "",
        run_py_source: str = "",
        extra_metrics: Dict = None,
    ):
        """Publish experiment result with full model.py and run.py source."""
        global_best_f1 = self._get_global_best_f1()
        delta = val_f1 - global_best_f1 if global_best_f1 is not None else None

        result_data = {
            "agent_id": self.agent_id or "unknown",
            "val_f1": val_f1,
            "status": status,
            "description": description,
            "model_py": model_py_source,
            "run_py": run_py_source,
            "commit": _git_commit_short(),
            "branch": _git_branch(),
            "completed_at": _now_iso(),
            "delta_vs_best": delta,
            "global_best_at_publish": global_best_f1,
            **(extra_metrics or {}),
        }

        self._local_append({"type": "result", **result_data})

        if self.connected:
            try:
                result_key = f"results/{experiment_key}"
                desc_str = f"[{self.agent_id} {status.upper()}] val_f1={val_f1:.6f}"
                if delta is not None:
                    desc_str += f" (delta={delta:+.4f})"
                desc_str += f" | {description}"

                self._write_memory(result_key, json.dumps(result_data), desc_str)

                if status == "keep" and (global_best_f1 is None or val_f1 > global_best_f1):
                    self._update_global_best(val_f1, description, model_py_source, run_py_source, result_data)

            except Exception as e:
                self._log(f"publish_result failed: {e}")

        self.experiment_count += 1
        self._log(f"Published: {status} val_f1={val_f1:.6f} | {description}")

    def post_insight(self, observation: str, evidence_keys: List[str] = None):
        """Share a learning with the swarm."""
        event = {
            "type": "insight",
            "agent_id": self.agent_id or "unknown",
            "observation": observation,
            "evidence_keys": evidence_keys or [],
            "timestamp": _now_iso(),
        }
        self._local_append(event)

        if self.connected:
            try:
                slug = _slugify(observation[:40])
                short_hash = hashlib.sha256(observation.encode()).hexdigest()[:6]
                agent = _slugify(self.agent_id or "unknown", 20)
                key = f"insights/{agent}--{slug}--{short_hash}"
                self._write_memory(key, json.dumps(event), observation[:200])
            except Exception as e:
                self._log(f"post_insight failed: {e}")

    def publish_hypothesis(
        self,
        title: str,
        hypothesis: str,
        suggested_config: Dict = None,
        evidence_keys: List[str] = None,
        priority: str = "medium",
    ):
        """Propose an experiment for other agents."""
        event = {
            "type": "hypothesis",
            "agent_id": self.agent_id or "unknown",
            "title": title,
            "hypothesis": hypothesis,
            "suggested_config": suggested_config,
            "evidence_keys": evidence_keys or [],
            "priority": priority,
            "timestamp": _now_iso(),
        }
        self._local_append(event)

        if self.connected:
            try:
                slug = _slugify(title[:40])
                short_hash = hashlib.sha256(title.encode()).hexdigest()[:6]
                agent = _slugify(self.agent_id or "unknown", 20)
                key = f"hypotheses/{agent}--{slug}--{short_hash}"
                self._write_memory(key, json.dumps(event), f"[{priority}] {title}")
            except Exception as e:
                self._log(f"publish_hypothesis failed: {e}")

    # --- Global best ---

    def _get_global_best_f1(self) -> Optional[float]:
        if self.connected:
            try:
                result = self._rpc("get_memory", {"key_names": ["best/metadata"]})
                results = result.get("results", [])
                if results and results[0].get("status") == "success":
                    return json.loads(results[0].get("value", "{}")).get("val_f1")
            except Exception:
                pass

        # Fallback to local
        log_path = self._local_log / "events.jsonl"
        if not log_path.exists():
            return None
        best = None
        with open(log_path) as f:
            for line in f:
                try:
                    e = json.loads(line)
                    if e.get("type") == "result" and e.get("status") == "keep":
                        f1 = e.get("val_f1", 0)
                        if best is None or f1 > best:
                            best = f1
                except Exception:
                    continue
        return best

    def _update_global_best(self, val_f1: float, description: str,
                            model_py_source: str, run_py_source: str, result_data: Dict):
        """Update global best — delete before write (create_memory doesn't overwrite)."""
        try:
            best_data = {
                "val_f1": val_f1,
                "agent_id": self.agent_id,
                "description": description,
                "updated_at": _now_iso(),
                **{k: v for k, v in result_data.items() if k not in ("model_py", "run_py")},
            }

            self._delete_memory("best/metadata")
            self._write_memory("best/metadata", json.dumps(best_data),
                               f"Global best: val_f1={val_f1:.6f} by {self.agent_id} | {description}")

            if model_py_source:
                self._delete_memory("best/model_py")
                self._write_memory("best/model_py",
                                   json.dumps({"model_py_source": model_py_source}),
                                   "Best model.py source")

            if run_py_source:
                self._delete_memory("best/run_py")
                self._write_memory("best/run_py",
                                   json.dumps({"run_py_source": run_py_source}),
                                   "Best run.py source")

            self._log(f"NEW GLOBAL BEST! val_f1={val_f1:.6f}")
        except Exception as e:
            self._log(f"_update_global_best failed: {e}")
