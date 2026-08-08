"""BTC 5m 量化终端启动入口（FastAPI + 静态单页）。

    python app.py            # 默认 0.0.0.0:8501
    python app.py --port 9000
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()

    from src.web.app import main

    main(host=args.host, port=args.port)
