"""Human-written experiment intent, kept outside optimizer/model hyperparameters."""


def training_description(config, *, allow_legacy=False):
    value = config.get("description")
    if value is None and allow_legacy:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Training config requires a nonempty top-level description explaining "
                         "the experiment intent, architecture, and hyperparameter choices")
    return value.strip()
