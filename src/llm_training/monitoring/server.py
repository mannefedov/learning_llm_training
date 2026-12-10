"""Read-only local HTTP dashboard; tail complete records without loading model weights."""

from collections import deque
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import math
from pathlib import Path
import threading
import time
import sys
from urllib.parse import parse_qs, urlparse

from llm_training.experiments.registry import token_origin, tokens_per_update

STATIC = Path(__file__).with_name('static')


def flatten(value, prefix=''):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from flatten(child, f'{prefix}.{key}' if prefix else key)
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        yield prefix, value


class Tail:
    def __init__(self, path, limit=4000):
        self.path, self.rows = path, deque(maxlen=limit)
        self.offset = 0
        self.inode = None
        self.header = None
        self.signature = None

    def read(self):
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            self.rows.clear()
            self.offset, self.inode, self.header, self.signature = 0, None, None, None
            return self.rows
        signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if signature == self.signature:
            return self.rows
        if stat.st_ino != self.inode or stat.st_size < self.offset or (
                self.signature and stat.st_size == self.offset and stat.st_mtime_ns != self.signature[2]):
            self.rows.clear()
            self.offset, self.header = 0, None
        self.inode = stat.st_ino
        with self.path.open('rb') as file:
            file.seek(self.offset)
            while True:
                before = file.tell()
                line = file.readline()
                if not line.endswith(b'\n'):
                    self.offset = before  # Retry incomplete writes at the next poll.
                    break
                self.offset = file.tell()
                try:
                    text = line.decode('utf-8')
                    if self.path.suffix == '.csv':
                        values = next(csv.reader([text]))
                        if self.header is None:
                            self.header = values
                            continue
                        if len(values) != len(self.header):
                            continue
                        raw = dict(zip(self.header, values))
                        row = {k: float(v) for k, v in raw.items() if v and k != 'step'}
                        row['step'] = int(raw['step'])
                    else:
                        row = json.loads(text)
                    if isinstance(row, dict) and isinstance(row.get('step'), (int, float)):
                        # Discard diagnostic shapes and nested arrays, retain all scalar channels.
                        self.rows.append({sys.intern(k): v for k, v in flatten(row)})
                except (ValueError, KeyError, UnicodeDecodeError, StopIteration):
                    continue
        self.signature = signature
        return self.rows


class Run:
    def __init__(self, path, limit):
        self.path = path
        self.metadata = {}
        self.tails = {name: Tail(path / filename, limit) for name, filename in (
            ('eval', 'metrics.csv'), ('live', 'live.jsonl'), ('stats', 'statistics.jsonl'))}

    def meta(self):
        try:
            self.metadata = json.loads((self.path / 'metadata.json').read_text())
        except (OSError, ValueError):
            pass  # metadata.json may briefly be mid-write during finalization.
        return self.metadata

    def payload(self, channels=(), tensor_metric=None):
        metadata = self.meta()
        checkpoint = {}
        try:
            checkpoint = json.loads((self.path / 'checkpoint.json').read_text())
        except (OSError, ValueError):
            pass
        base, _ = token_origin(metadata, checkpoint)
        start = metadata.get('start_step', 0)
        tpu = tokens_per_update(metadata)
        result = {}
        available = set()
        wanted = {'step', 'interval.gradient_norm_mean', 'interval.gradient_norm_max',
                  'interval.clipped_fraction', *channels}
        for name, tail in self.tails.items():
            normalized = []
            for record in tail.read():
                if name == 'stats':
                    available.update(record)
                    row = {key: record[key] for key in wanted if key in record}
                    if tensor_metric in {'relative_update', 'update_rms', 'gradient_rms', 'weight_rms'}:
                        suffixes = {tensor_metric, 'elements'}
                        if tensor_metric == 'relative_update':
                            suffixes.update({'update_rms', 'weight_rms'})
                        row.update((key, value) for key, value in record.items()
                                   if key.startswith('tensors.') and key.rsplit('.', 1)[-1] in suffixes)
                else:
                    row = dict(record)
                local = row.get('tokens_processed', (row['step'] - start) * tpu)
                row['total_tokens'] = row.get('tokens_processed_total', base + local)
                normalized.append(row)
            result[name] = normalized
        samples = ''
        try:
            with (self.path / 'samples.txt').open('rb') as file:
                file.seek(max(0, self.path.joinpath('samples.txt').stat().st_size - 32768))
                samples = file.read().decode('utf-8', errors='replace')
        except OSError:
            pass
        modified = max((tail.path.stat().st_mtime for tail in self.tails.values() if tail.path.exists()), default=0)
        return dict(id=self.path.name, metadata=metadata, records=result, samples=samples,
                    tokens_before_start=base,
                    channels=sorted(available - {'step', 'schema_version'}),
                    last_update=modified, now=time.time(),
                    live_every=metadata.get('monitoring_config', {}).get('every'),
                    retained_points=self.tails['live'].rows.maxlen)


class Dashboard:
    def __init__(self, root, run=None, limit=4000):
        self.root, self.single = Path(root).resolve(), Path(run).resolve() if run else None
        self.limit, self.runs = limit, {}
        self.lock = threading.Lock()

    def discover(self):
        paths = [self.single] if self.single else sorted(self.root.iterdir()) if self.root.is_dir() else []
        current = {}
        for path in paths:
            if path.is_dir() and any((path / name).is_file() for name in ('metadata.json', 'metrics.csv', 'live.jsonl')):
                if path.name not in self.runs:
                    self.runs[path.name] = Run(path, self.limit)
                current[path.name] = self.runs[path.name]
        # A --run viewer can still show that run's sibling-directory ancestors.
        # Resolve only catalog-style names under the same artifacts directory.
        if self.single and self.single.name in current:
            run = current[self.single.name]
            for _ in range(31):
                relation = self.lineage(run, current)
                if not relation or relation['parent_id'] in current:
                    break
                path = self.single.parent / relation['parent_id']
                if not path.is_dir() or not any((path / name).is_file() for name in ('metadata.json', 'metrics.csv', 'live.jsonl')):
                    break
                if path.name not in self.runs:
                    self.runs[path.name] = Run(path, self.limit)
                run = self.runs[path.name]
                current[path.name] = run
        return current

    def lineage(self, run, registered):
        metadata = run.meta()
        source = metadata.get('resumed_from')
        if not source:
            return None
        path = Path(source)
        if path.suffix in {'.json', '.pt'}:
            path = path.parent
        if path.parent.name == 'checkpoints':
            path = path.parent.parent
        # Match stored run names, allowing a moved artifacts root. Never open a
        # path supplied in the URL or follow a metadata path outside this catalog.
        parent = path.name
        return dict(parent_id=parent, parent_available=parent in registered,
                    fork_step=metadata.get('start_step', 0))

    def payload(self, run, registered, channels=(), tensor_metric=None, ancestors=False):
        def read(current):
            result = current.payload(channels, tensor_metric)
            relation = self.lineage(current, registered)
            if relation:
                relation['fork_tokens'] = result['tokens_before_start']
            result['lineage'] = relation
            return result

        result = read(run)
        result['ancestors'] = []
        current, visited = result, {run.path.name}
        if ancestors:
            while current['lineage'] and current['lineage']['parent_available']:
                relation = current['lineage']
                name = relation['parent_id']
                if name in visited or len(visited) >= 32:
                    result['lineage_warning'] = 'Resume lineage contains a cycle or exceeds 32 runs.'
                    break
                visited.add(name)
                parent = read(registered[name])
                # Parent may have continued after this fork; include only history
                # through the checkpoint actually resumed by this child.
                parent['records'] = {key: [row for row in rows if row['step'] <= relation['fork_step']]
                                     for key, rows in parent['records'].items()}
                result['ancestors'].append(parent)
                current = parent
        return result

    def handler(self):
        dashboard = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, body, content_type='application/json', status=200):
                self.send_response(status)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                url = urlparse(self.path)
                if url.path == '/api/runs':
                    with dashboard.lock:
                        rows = []
                        registered = dashboard.discover()
                        for name, run in registered.items():
                            m = run.meta()
                            rows.append(dict(id=name, status=m.get('status', 'unknown'),
                                             started_at=m.get('started_at', ''),
                                             description=m.get('description'), parameters=m.get('parameter_count'),
                                             lineage=dashboard.lineage(run, registered)))
                    return self.send(json.dumps(sorted(rows, key=lambda x:x['started_at'], reverse=True)).encode())
                if url.path == '/api/run':
                    name = parse_qs(url.query).get('id', [''])[0]
                    with dashboard.lock:
                        registered = dashboard.discover()
                        run = registered.get(name)  # Only registered IDs, never URL file paths.
                        if run is None:
                            return self.send(b'{"error":"Unknown run"}', status=404)
                        channels = parse_qs(url.query).get('channel', [])
                        tensor_metric = parse_qs(url.query).get('tensor_metric', [None])[0]
                        ancestors = parse_qs(url.query).get('ancestors', ['0'])[0] == '1'
                        data = dashboard.payload(run, registered, channels, tensor_metric, ancestors)
                    return self.send(json.dumps(data, allow_nan=False).encode())
                assets = {'/': ('index.html', 'text/html; charset=utf-8'),
                          '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
                          '/parameters.mjs': ('parameters.mjs', 'text/javascript; charset=utf-8'),
                          '/branches.mjs': ('branches.mjs', 'text/javascript; charset=utf-8'),
                          '/style.css': ('style.css', 'text/css; charset=utf-8')}
                if url.path == '/plotly.js':
                    spec = importlib.util.find_spec('plotly')
                    if spec is None:
                        return self.send(b'Install the monitoring extra', 'text/plain', 503)
                    path = Path(spec.origin).parent / 'package_data/plotly.min.js'
                    return self.send(path.read_bytes(), 'text/javascript; charset=utf-8')
                if url.path in assets:
                    name, mime = assets[url.path]
                    return self.send((STATIC / name).read_bytes(), mime)
                self.send(b'{"error":"Not found"}', status=404)
        return Handler


def make_server(root, *, run=None, port=8766, limit=4000):
    dashboard = Dashboard(root, run, limit)
    return ThreadingHTTPServer(('127.0.0.1', port), dashboard.handler())
