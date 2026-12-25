from dataclasses import dataclass
import json


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    url: str
    api_key_env: str | None = None
    default_model: str = ""
    models: tuple[str, ...] = ()
    reasoning_effort_default: str | None = None
    strip_fields: tuple[str, ...] = ()
    strip_message_name: bool = False
    strip_tool_call_extra_content: bool = False
    inject_missing_thought_signature: bool = False
    reject_n_not_one: bool = False
    max_concurrency: int | None = None
    kind: str = "openai_compat"


def parse_providers(raw: str) -> list[ProviderConfig]:
    """Parse PROVIDERS_CONFIG JSON array into validated ProviderConfig objects.

    Backward-compatible with Stage 1 entries containing only 'name' and 'url'.
    """
    data = json.loads(raw)
    if not isinstance(data, list) or not data:
        raise ValueError("PROVIDERS_CONFIG must be a non-empty JSON list.")

    providers: list[ProviderConfig] = []
    seen: set[str] = set()
    for item in data:
        if not isinstance(item, dict) or "name" not in item or "url" not in item:
            raise ValueError("Each provider entry must have 'name' and 'url'.")
        name = str(item["name"]).strip()
        url = str(item["url"]).strip().rstrip("/")
        if not name or not url:
            raise ValueError("Provider 'name' and 'url' must be non-empty.")
        if name in seen:
            raise ValueError(f"Duplicate provider name: {name}")
        seen.add(name)

        api_key_env = item.get("api_key_env")
        if api_key_env is not None:
            api_key_env = str(api_key_env).strip() or None

        raw_default_model = item.get("default_model")
        raw_models = item.get("models")
        if raw_models is None:
            stripped_default = str(raw_default_model).strip() if raw_default_model is not None else ""
            default_model = stripped_default or f"{name}-model"
            models = (default_model,)
        elif isinstance(raw_models, list) and raw_models:
            models = tuple(str(m).strip() for m in raw_models if str(m).strip())
            if not models:
                raise ValueError(f"Provider '{name}' field 'models' must be a non-empty list.")
            if raw_default_model is None or not str(raw_default_model).strip():
                default_model = models[0]
            else:
                default_model = str(raw_default_model).strip()
                if default_model not in models:
                    raise ValueError(
                        f"Provider '{name}' default_model '{default_model}' must be in 'models'."
                    )
        else:
            raise ValueError(f"Provider '{name}' field 'models' must be a non-empty list.")

        reasoning_effort_default = item.get("reasoning_effort_default")
        if reasoning_effort_default is not None:
            reasoning_effort_default = str(reasoning_effort_default).strip() or None

        raw_strip = item.get("strip_fields")
        if raw_strip is None:
            strip_fields: tuple[str, ...] = ()
        elif isinstance(raw_strip, list):
            strip_fields = tuple(str(f).strip() for f in raw_strip if str(f).strip())
        else:
            raise ValueError(f"Provider '{name}' field 'strip_fields' must be a list.")

        raw_strip_name = item.get("strip_message_name", False)
        if not isinstance(raw_strip_name, bool):
            raise ValueError(f"Provider '{name}' field 'strip_message_name' must be a boolean.")
        strip_message_name = raw_strip_name

        raw_strip_extra = item.get("strip_tool_call_extra_content", False)
        if not isinstance(raw_strip_extra, bool):
            raise ValueError(
                f"Provider '{name}' field 'strip_tool_call_extra_content' must be a boolean."
            )
        strip_tool_call_extra_content = raw_strip_extra

        raw_inject_sig = item.get("inject_missing_thought_signature", False)
        if not isinstance(raw_inject_sig, bool):
            raise ValueError(
                f"Provider '{name}' field 'inject_missing_thought_signature' must be a boolean."
            )
        inject_missing_thought_signature = raw_inject_sig

        raw_reject_n = item.get("reject_n_not_one", False)
        if not isinstance(raw_reject_n, bool):
            raise ValueError(f"Provider '{name}' field 'reject_n_not_one' must be a boolean.")
        reject_n_not_one = raw_reject_n

        raw_max_conc = item.get("max_concurrency")
        if raw_max_conc is None:
            max_concurrency: int | None = None
        elif isinstance(raw_max_conc, int) and not isinstance(raw_max_conc, bool) and raw_max_conc >= 0:
            max_concurrency = raw_max_conc
        else:
            raise ValueError(f"Provider '{name}' field 'max_concurrency' must be a non-negative integer.")

        kind = str(item.get("kind") or "openai_compat").strip()

        providers.append(
            ProviderConfig(
                name=name,
                url=url,
                api_key_env=api_key_env,
                default_model=default_model,
                models=models,
                reasoning_effort_default=reasoning_effort_default,
                strip_fields=strip_fields,
                strip_message_name=strip_message_name,
                strip_tool_call_extra_content=strip_tool_call_extra_content,
                inject_missing_thought_signature=inject_missing_thought_signature,
                reject_n_not_one=reject_n_not_one,
                max_concurrency=max_concurrency,
                kind=kind,
            )
        )
    return providers
