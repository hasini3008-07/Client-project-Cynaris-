"""
Entry point — run from ShopSmart_Retail/ directory.
"""
import os, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from backend.app import create_app
from config.settings import FLASK_HOST, FLASK_PORT, FLASK_DEBUG

app = create_app()

if __name__ == "__main__":
    print(f"\n{'='*55}")
    print(f"  ShopSmart Retail ML — Flask Server")
    print(f"  URL: http://127.0.0.1:{FLASK_PORT}")
    print(f"{'='*55}\n")
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
