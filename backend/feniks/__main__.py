"""Start the FENIKS backend:  python -m feniks"""

import logging
import socket

import uvicorn

from . import config


def _local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ip = _local_ip()
    print("\n  FENIKS wildfire detection backend")
    print(f"  Dashboard:        http://localhost:{config.PORT}")
    print(f"  For the camera:   BACKEND_HOST \"{ip}\", BACKEND_PORT {config.PORT}\n")
    uvicorn.run("feniks.server:app", host=config.HOST, port=config.PORT, log_level="warning")


if __name__ == "__main__":
    main()
