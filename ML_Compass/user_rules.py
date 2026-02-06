"""
Load user-defined oracle rules (and optionally pattern guidance) from config or directory.
Enables teams to add company-specific patterns without forking.
"""
from pathlib import Path
from typing import Dict, Any, List, Optional
import os
import json

# Env: path to a single file (YAML/JSON) or directory of YAML/JSON files
ML_COMPASS_RULES_ENV = "ML_COMPASS_RULES"


def _load_json(path: Path) -> Optional[List[Dict[str, Any]]]:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
        data = json.loads(text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "rules" in data:
            return data["rules"]
        return None
    except Exception:
        return None


def _load_yaml(path: Path) -> Optional[List[Dict[str, Any]]]:
    try:
        import yaml
        text = path.read_text(encoding="utf-8", errors="ignore")
        data = yaml.safe_load(text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "rules" in data:
            return data["rules"]
        return None
    except Exception:
        return None


def load_user_oracle_rules() -> List[Dict[str, Any]]:
    """
    Load extra oracle rules from ML_COMPASS_RULES (file or directory).
    Each rule: {"profile": dict, "pattern": str, "suggestion": str, "why": str}.
    Returns list of rules to be merged with built-in ORACLE_RULES (caller merges).
    """
    raw = os.environ.get(ML_COMPASS_RULES_ENV)
    if not raw:
        return []
    path = Path(raw).expanduser().resolve()
    if not path.exists():
        return []
    rules = []
    if path.is_file():
        if path.suffix in (".json",):
            loaded = _load_json(path)
        elif path.suffix in (".yaml", ".yml"):
            loaded = _load_yaml(path)
        else:
            loaded = _load_json(path) or _load_yaml(path)
        if loaded:
            for r in loaded:
                if isinstance(r, dict) and "profile" in r and "suggestion" in r:
                    rules.append({
                        "profile": r["profile"],
                        "pattern": r.get("pattern", "Custom"),
                        "suggestion": r["suggestion"],
                        "why": r.get("why", "User-defined rule."),
                    })
    else:
        for ext in ("*.json", "*.yaml", "*.yml"):
            for f in path.glob(ext):
                loaded = _load_json(f) if f.suffix == ".json" else _load_yaml(f)
                if loaded:
                    for r in loaded:
                        if isinstance(r, dict) and "profile" in r and "suggestion" in r:
                            rules.append({
                                "profile": r["profile"],
                                "pattern": r.get("pattern", "Custom"),
                                "suggestion": r["suggestion"],
                                "why": r.get("why", "User-defined rule."),
                            })
    return rules
