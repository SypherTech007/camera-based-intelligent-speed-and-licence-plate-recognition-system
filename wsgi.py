"""WSGI entry point for Gunicorn on production VPS"""
try:
    from .server import app, init_db
except ImportError:
    from server import app, init_db

init_db()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
