import argparse
import importlib.util
from pathlib import Path

from .server import make_server


def main():
    parser = argparse.ArgumentParser(description='Live local training plots; does not load models or use the GPU')
    parser.add_argument('--root', type=Path, default=Path('artifacts/pretraining'))
    parser.add_argument('--run', type=Path, help='Watch one run directory instead of the run picker')
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--points', type=int, default=4000, help='Recent records retained per file per selected run')
    args = parser.parse_args()
    if args.points < 2:
        parser.error('--points must be at least 2')
    if importlib.util.find_spec('plotly') is None:
        parser.error("Install the viewer dependency: python -m pip install -e '.[monitoring]'")
    if args.run and not args.run.is_dir():
        parser.error('--run must name an existing run directory')
    server = make_server(args.root, run=args.run, port=args.port, limit=args.points)
    print(f'Training monitor: http://127.0.0.1:{server.server_port} (Ctrl+C to stop)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
