"""Cheap scalar records between evaluations; no network or plotting dependencies."""

import json
import math
import time


def settings(config):
    value = config.get('monitoring', {})
    if not isinstance(value, dict) or set(value) - {'every'}:
        raise ValueError('monitoring supports only every (steps; 0 disables live scalars)')
    every = value.get('every', 10)
    if type(every) is not int or every < 0:
        raise ValueError('monitoring.every must be an integer >= 0')
    return {'every': every}


class LiveLog:
    def __init__(self, directory, metadata):
        self.path = directory / 'live.jsonl'
        self.every = settings({'monitoring': metadata.get('monitoring_config', {})})['every']
        self.start = metadata.get('start_step', 0)
        training, model = metadata.get('training_config', {}), metadata.get('model_config', {})
        self.tpu = metadata.get('tokens_per_update', training.get('batch_size', 0)
                                * training.get('gradient_accumulation_steps', 1) * model.get('context_length', 0))
        self.base = metadata.get('tokens_before_start', self.start * self.tpu)
        self.clip = training.get('grad_clip')
        self.file = None

    def __enter__(self):
        if self.every:
            self.file = self.path.open('x', encoding='utf-8')
        return self

    def record(self, step, train_loss, efficiency, learning_rate=None, gradient_norm=None):
        if self.file is None:
            return
        norm = float(gradient_norm) if gradient_norm is not None else None
        row = dict(step=step, train_loss=float(train_loss), learning_rate=learning_rate,
                   gradient_norm=norm, clip_scale=(min(1.0, self.clip / norm)
                   if self.clip is not None and norm is not None and norm > 0 else None),
                   **efficiency, tokens_processed_total=self.base + (step - self.start) * self.tpu,
                   timestamp=time.time())
        row = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in row.items()}
        self.file.write(json.dumps(row, allow_nan=False) + '\n')
        self.file.flush()

    def __exit__(self, *args):
        if self.file is not None:
            self.file.close()
