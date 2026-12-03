"""Configuration loading, saving, and built-in presets for LLM-Council."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

import tomli_w
from pydantic import BaseModel, Field

from llm_council.models import (
    DeliberationMode,
    EffortLevel,
    RepoAccessMode,
    SeatSpec,
    parse_seat_spec,
)


class ProviderSettings(BaseModel):
    binary_path: str | None = None
    default_model: str | None = None
    api_key_env: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    timeout_sec: float = 300.0
    extra_args: list[str] = Field(default_factory=list)


class PresetConfig(BaseModel):
    description: str
    mode: DeliberationMode = DeliberationMode.PEER_REVIEW
    effort: EffortLevel = EffortLevel.HIGH
    seats: list[str]
    chair: str = "auto"
    repo_access: RepoAccessMode = RepoAccessMode.NONE


def default_presets() -> dict[str, PresetConfig]:
    return {
        "flagship": PresetConfig(
            description="All 3 major subscriptions (Claude Opus 5.5, Codex 6.2 Sol, Antigravity Gemini 4 Neon) with peer review.",
            mode=DeliberationMode.PEER_REVIEW,
            effort=EffortLevel.HIGH,
            seats=[
                "claude:opus@high#systems",
                "codex:sol@high#security",
                "antigravity:neon@high#simplicity",
            ],
            chair="auto",
        ),
        "architecture-rfc": PresetConfig(
            description="Deep product & system architecture council producing an ADR/RFC with Mermaid diagrams and trade-offs.",
            mode=DeliberationMode.RFC,
            effort=EffortLevel.HIGH,
            seats=[
                "claude:opus@high#systems",
                "codex:astra@high#security",
                "antigravity:neon@xhigh#product",
                "openrouter:deepseek/deepseek-r1:free@high#simplicity",
            ],
            chair="claude:opus@max",
        ),
        "plan-gate": PresetConfig(
            description="Pre-implementation Decision Gate (APPROVE / APPROVE_WITH_CHANGES / BLOCK) for plans and git diffs.",
            mode=DeliberationMode.GATE,
            effort=EffortLevel.HIGH,
            seats=[
                "claude:sonnet@high#systems",
                "codex:sol@high#security",
                "antigravity:carbon@high#simplicity",
            ],
            chair="auto",
        ),
        "red-team": PresetConfig(
            description="Adversarial debate with proposers vs. Devil's Advocate red-team critic.",
            mode=DeliberationMode.DEBATE,
            effort=EffortLevel.HIGH,
            seats=[
                "claude:opus@high#systems",
                "antigravity:hydrogen@high#simplicity",
                "codex:astra@xhigh#devil-advocate",
            ],
            chair="claude:opus@high",
        ),
        "hybrid-saver": PresetConfig(
            description="Quota-friendly mix: free/local proposers + 1 subscription prover + subscription Chair.",
            mode=DeliberationMode.PEER_REVIEW,
            effort=EffortLevel.MEDIUM,
            seats=[
                "openrouter:deepseek/deepseek-r1:free@high#systems",
                "groq:llama-3.3-70b-versatile@medium#simplicity",
                "ollama@medium#security",
                "claude@medium#product",
            ],
            chair="claude@high",
        ),
        "free-moa": PresetConfig(
            description="100% free Mixture-of-Agents layered refinement across OpenRouter :free, Groq, and local Ollama.",
            mode=DeliberationMode.MOA,
            effort=EffortLevel.HIGH,
            seats=[
                "openrouter:deepseek/deepseek-r1:free@high#systems",
                "groq:llama-3.3-70b-versatile@high#simplicity",
                "ollama@high#security",
            ],
            chair="openrouter:deepseek/deepseek-r1:free@high",
        ),
    }


def default_provider_settings() -> dict[str, ProviderSettings]:
    return {
        "claude": ProviderSettings(default_model="sonnet", timeout_sec=360.0),
        "codex": ProviderSettings(default_model=None, timeout_sec=360.0),
        "antigravity": ProviderSettings(default_model=None, timeout_sec=360.0),
        "ollama": ProviderSettings(
            base_url="http://localhost:11434/v1",
            default_model=None,
            timeout_sec=240.0,
        ),
        "openrouter": ProviderSettings(
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
            default_model="deepseek/deepseek-r1:free",
            timeout_sec=180.0,
        ),
        "groq": ProviderSettings(
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
            default_model="llama-3.3-70b-versatile",
            timeout_sec=120.0,
        ),
        "cerebras": ProviderSettings(
            base_url="https://api.cerebras.ai/v1",
            api_key_env="CEREBRAS_API_KEY",
            default_model="llama-3.3-70b",
            timeout_sec=120.0,
        ),
    }


class CouncilConfig(BaseModel):
    default_preset: str = "flagship"
    max_concurrency: int = 5
    max_context_chars: int = 320_000
    runs_dir: str | None = None
    providers: dict[str, ProviderSettings] = Field(default_factory=default_provider_settings)
    presets: dict[str, PresetConfig] = Field(default_factory=default_presets)

    def get_api_key(self, provider: str) -> str | None:
        settings = self.providers.get(provider)
        if not settings:
            return None
        if settings.api_key:
            return settings.api_key
        if settings.api_key_env:
            return os.environ.get(settings.api_key_env)
        return None

    def resolve_preset_seats(self, preset_name: str, effort_override: EffortLevel | None = None) -> tuple[PresetConfig, list[SeatSpec], SeatSpec | str]:
        if preset_name not in self.presets:
            available = ", ".join(sorted(self.presets.keys()))
            raise ValueError(f"Unknown preset '{preset_name}'. Available presets: {available}")
        preset = self.presets[preset_name]
        eff = effort_override or preset.effort
        seats = [parse_seat_spec(s, default_effort=eff) for s in preset.seats]
        if effort_override is not None:
            seats = [s.model_copy(update={"effort": effort_override}) for s in seats]
        chair: SeatSpec | str = "auto" if preset.chair.strip().lower() == "auto" else parse_seat_spec(preset.chair, default_effort=eff)
        return preset, seats, chair


def validate_preset_config(preset: PresetConfig) -> PresetConfig:
    """Validate that a preset has ≥1 valid seat spec and a valid chair spec."""
    if not preset.seats:
        raise ValueError("Preset must contain at least one seat specification.")
    for seat_str in preset.seats:
        parse_seat_spec(seat_str, default_effort=preset.effort)
    if preset.chair.strip().lower() != "auto":
        parse_seat_spec(preset.chair, default_effort=preset.effort)
    return preset


def target_config_path(local: bool = False, cwd: str | Path | None = None) -> Path:
    if local:
        base = Path(cwd) if cwd else Path.cwd()
        return (base / "council.toml").resolve()
    return user_config_path()


def _read_raw_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("rb") as f:
        return tomllib.load(f)


def _write_raw_toml(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        tomli_w.dump(data, f)
    return path


def get_preset_sources(cwd: str | Path | None = None) -> dict[str, str]:
    """Return mapping of `preset_name -> 'built-in' | 'user' | 'user (override)' | 'local' | 'local (override)'`."""
    builtins = set(default_presets().keys())
    sources: dict[str, str] = {name: "built-in" for name in builtins}

    user_raw = _read_raw_toml(user_config_path())
    for name in (user_raw.get("presets") or {}).keys():
        sources[name] = "user (override)" if name in builtins else "user"

    local_path = target_config_path(local=True, cwd=cwd)
    local_raw = _read_raw_toml(local_path)
    for name in (local_raw.get("presets") or {}).keys():
        sources[name] = "local (override)" if name in builtins else "local"

    return sources


def upsert_preset(
    name: str,
    preset: PresetConfig,
    set_default: bool = False,
    local: bool = False,
    cwd: str | Path | None = None,
) -> Path:
    """Validate and save/update a single preset in `~/.llm-council/config.toml` (or `<cwd>/council.toml` if `local=True`)."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Preset name cannot be empty.")
    validate_preset_config(preset)

    path = target_config_path(local=local, cwd=cwd)
    raw = _read_raw_toml(path)
    presets_tbl = raw.setdefault("presets", {})
    presets_tbl[clean_name] = preset.model_dump(mode="json")
    if set_default:
        raw["default_preset"] = clean_name
    return _write_raw_toml(path, raw)


def set_default_preset(
    name: str,
    local: bool = False,
    cwd: str | Path | None = None,
) -> Path:
    """Set `default_preset` in user or local config after verifying it exists."""
    cfg = load_config(cwd=cwd)
    clean_name = name.strip()
    if clean_name not in cfg.presets:
        available = ", ".join(sorted(cfg.presets.keys()))
        raise ValueError(f"Unknown preset '{clean_name}'. Available presets: {available}")

    path = target_config_path(local=local, cwd=cwd)
    raw = _read_raw_toml(path)
    raw["default_preset"] = clean_name
    return _write_raw_toml(path, raw)


def delete_preset(
    name: str,
    local: bool = False,
    cwd: str | Path | None = None,
) -> tuple[Path, str]:
    """Delete a custom preset (or remove an override of a built-in preset, restoring factory defaults).

    Returns `(config_path, status_action)` where `status_action` is `'deleted'` or `'reset_to_builtin'`.
    """
    clean_name = name.strip()
    builtins = default_presets()
    path = target_config_path(local=local, cwd=cwd)
    raw = _read_raw_toml(path)
    presets_tbl = raw.get("presets") or {}

    if clean_name not in presets_tbl:
        if clean_name in builtins:
            raise ValueError(f"Preset '{clean_name}' is a built-in preset with no custom override in {path}.")
        raise ValueError(f"Preset '{clean_name}' was not found in {path}.")

    del presets_tbl[clean_name]
    if not presets_tbl:
        raw.pop("presets", None)

    if raw.get("default_preset") == clean_name and clean_name not in builtins:
        raw["default_preset"] = "flagship"

    _write_raw_toml(path, raw)
    action = "reset_to_builtin" if clean_name in builtins else "deleted"
    return path, action


def user_config_path() -> Path:
    override = os.environ.get("LLM_COUNCIL_CONFIG")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".llm-council" / "config.toml"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def load_config(cwd: str | Path | None = None) -> CouncilConfig:
    """Load merged configuration from defaults -> `~/.llm-council/config.toml` -> `<cwd>/council.toml`."""
    data = CouncilConfig().model_dump(mode="json")

    global_cfg = user_config_path()
    if global_cfg.is_file():
        with global_cfg.open("rb") as f:
            user_data = tomllib.load(f)
        data = _deep_merge(data, user_data)

    work_dir = Path(cwd) if cwd else Path.cwd()
    local_cfg = work_dir / "council.toml"
    if local_cfg.is_file():
        with local_cfg.open("rb") as f:
            local_data = tomllib.load(f)
        data = _deep_merge(data, local_data)

    return CouncilConfig.model_validate(data)


def save_user_config(config: CouncilConfig, path: Path | None = None) -> Path:
    """Serialize `CouncilConfig` cleanly to `~/.llm-council/config.toml` (stripping None values)."""
    target = path or user_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)

    def _strip_nones(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _strip_nones(v) for k, v in obj.items() if v is not None}
        if isinstance(obj, list):
            return [_strip_nones(x) for x in obj if x is not None]
        return obj

    clean_dict = _strip_nones(config.model_dump(mode="json"))
    with target.open("wb") as f:
        tomli_w.dump(clean_dict, f)
    return target
