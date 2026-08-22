"""
Application launcher for Financial Report Analyzer.
Handles both development and frozen (PyInstaller) environments.
"""
import argparse
import atexit
import logging
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Optional, List

# Configure logging before anything else
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_base_paths() -> tuple[Path, Path]:
    """Get base path for the application and executable."""
    if getattr(sys, "frozen", False):
        # PyInstaller frozen executable
        try:
            base = Path(sys._MEIPASS)
        except AttributeError:
            base = Path(sys.executable).parent
        exe = Path(sys.executable).parent
        logger.info(f"Running in frozen mode (base: {base})")
    else:
        # Development mode - use the src directory
        base = Path(__file__).parent.parent / "src"  # ✅ Changed to include src/
        exe = base
        logger.info(f"Running in development mode (base: {base})")

    sys.path.insert(0, str(base))
    return base, exe


def find_free_port(start_port: int = 8501, max_attempts: int = 100) -> int:
    """Find an available port starting from start_port."""
    for port in range(start_port, start_port + max_attempts):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", port))
            sock.close()
            logger.debug(f"Found free port: {port}")
            return port
        except OSError:
            continue

    raise RuntimeError(f"No free port found in range {start_port}-{start_port+max_attempts}")


def load_keys_file(keys_file: Path) -> dict:
    """Load API keys from keys.txt file."""
    if not keys_file.exists():
        logger.warning(f"Keys file not found: {keys_file}")
        return {}

    keys = {}
    with open(keys_file) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            # Parse key=value, handling quoted values
            if "=" not in line:
                logger.warning(f"Line {line_no}: no '=' found, skipping: {line}")
                continue

            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"\'')

            if key and value:
                keys[key] = value
                os.environ[key] = value
                logger.debug(f"Loaded key: {key}")
            else:
                logger.warning(f"Line {line_no}: invalid key or value, skipping: {line}")

    return keys


def wait_for_server(port: int, timeout: int = 10) -> bool:
    """Wait for Streamlit server to become responsive."""
    logger.info(f"Waiting for server on port {port}...")
    start = time.time()

    while time.time() - start < timeout:
        try:
            # Try to connect to the health endpoint
            import requests
            response = requests.get(f"http://localhost:{port}/_stcore/health", timeout=1)
            if response.status_code == 200:
                logger.info("Server is ready")
                return True
        except (ImportError, requests.RequestException):
            # requests might not be installed, fallback to socket check
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.connect(("127.0.0.1", port))
                sock.close()
                logger.info("Server is ready")
                return True
            except OSError:
                pass

        time.sleep(0.5)

    logger.warning(f"Server not ready after {timeout}s timeout")
    return False


def open_browser(port: int, wait: bool = True, timeout: int = 10):
    """Open browser once server is ready."""
    if wait:
        ready = wait_for_server(port, timeout)
        if not ready:
            logger.warning(f"Server may not be ready, opening anyway...")

    url = f"http://localhost:{port}"
    logger.info(f"Opening browser: {url}")
    webbrowser.open(url)


def build_streamlit_args(app_path: Path, port: int, extra_args: Optional[List[str]] = None) -> List[str]:
    """Build command-line arguments for Streamlit."""
    args = [
        "streamlit", "run", str(app_path),
        "--server.port", str(port),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
        "--server.enableXsrfProtection", "false",
        "--server.enableCORS", "false",  # For local desktop app
    ]

    if extra_args:
        args.extend(extra_args)

    return args


def run_streamlit(app_path: Path, port: int, open_browser_after_start: bool = True) -> int:
    """Launch Streamlit with the specified app."""
    from streamlit.web import cli as stcli

    # Build arguments
    sys.argv = build_streamlit_args(app_path, port)
    logger.info(f"Starting Streamlit with app: {app_path}")
    logger.info(f"Port: {port}")
    logger.info(f"Args: {sys.argv}")

    # Open browser in background
    if open_browser_after_start:
        threading.Thread(target=open_browser, args=(port,), daemon=True).start()

    # Launch Streamlit
    try:
        return stcli.main()
    except Exception as e:
        logger.error(f"Failed to start Streamlit: {e}")
        logger.error("Make sure all dependencies are installed:")
        logger.error("  pip install -r requirements.txt")
        return 1


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Financial Report Analyzer",
        epilog="Example: python run_app.py --port 8502 --data-dir ./my_data"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Port to run the app on (default: 8501)"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="Directory for data storage (default: ./data)"
    )
    parser.add_argument(
        "--keys-file",
        type=str,
        help="Path to keys.txt file (default: ./keys.txt)"
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Don't open browser automatically"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.info("Verbose logging enabled")

    # Get paths
    base_path, exe_path = get_base_paths()
    app_path = base_path / "app.py"

    # Verify app exists
    if not app_path.exists():
        logger.error(f"App file not found: {app_path}")
        logger.error(f"Base path: {base_path}")
        logger.error(f"Current directory: {Path.cwd()}")
        return 1

    logger.info(f"App path: {app_path}")

    # Load API keys
    keys_file = Path(args.keys_file) if args.keys_file else exe_path / "keys.txt"
    keys = load_keys_file(keys_file)

    if not keys:
        logger.warning("No API keys loaded - Groq and Gemini will fail")
    elif "GROQ_API_KEY" not in keys or "GEMINI_API_KEY" not in keys:
        logger.warning(f"Missing required keys. Found: {list(keys.keys())}")
        logger.warning("Set GROQ_API_KEY and GEMINI_API_KEY in keys.txt")

    # Set data directory
    os.environ["FINANCIAL_ANALYZER_DATA_DIR"] = str(Path(args.data_dir).absolute())
    logger.info(f"Data directory: {os.environ['FINANCIAL_ANALYZER_DATA_DIR']}")

    # Find free port
    try:
        port = find_free_port(args.port)
        if port != args.port:
            logger.info(f"Port {args.port} in use, using {port}")
    except RuntimeError as e:
        logger.error(str(e))
        return 1

    # Launch Streamlit
    return run_streamlit(
        app_path=app_path,
        port=port,
        open_browser_after_start=not args.no_browser
    )


if __name__ == "__main__":
    sys.exit(main())
