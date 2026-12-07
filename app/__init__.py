from pathlib import Path
from flask import Flask, send_from_directory
from .routes import bp

def create_app():
    base = Path(__file__).resolve().parents[1]
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "change-this-secret-key"
    app.config["UPLOAD_FOLDER"] = str(base / "uploads")
    app.config["OUTPUT_FOLDER"] = str(base / "outputs")
    app.register_blueprint(bp)
    @app.get("/outputs/<path:filename>")
    def output_file(filename):
        return send_from_directory(app.config["OUTPUT_FOLDER"], filename)
    return app
