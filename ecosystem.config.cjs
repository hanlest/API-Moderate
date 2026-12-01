const path = require("path");

const root = __dirname;
const host = process.env.OPENMODERATE_HOST || "127.0.0.1";
const port = process.env.OPENMODERATE_PORT || "8065";
const pythonExe = process.env.PYTHON_EXE || "python";

module.exports = {
  apps: [
    {
      name: "API-Moderate",
      cwd: root,
      script: pythonExe,
      args: `-m uvicorn openmoderate.server.app:app --host ${host} --port ${port}`,
      interpreter: "none",
      exec_mode: "fork",
      windowsHide: true,
      autorestart: true,
      max_restarts: 15,
      min_uptime: "10s",
      env: {
        PYTHONPATH: path.join(root, "src"),
        OPENMODERATE_API_KEY: "",
        OPENMODERATE_CONFIG: path.join(root, "examples", "policy-music-video.yaml"),
        OPENMODERATE_ALLOW_YOUTUBE: "true",
        OPENMODERATE_ALLOW_LOCAL_PATHS: "true",
        OPENMODERATE_HOST: host,
        OPENMODERATE_PORT: port,
        OPENMODERATE_MAX_VIDEO_SECONDS: "3600",
        OPENMODERATE_MAX_VIDEO_BYTES: "524288000",
        OPENMODERATE_PRELOAD: "false",
        OPENMODERATE_IDLE_UNLOAD_SECONDS: "60",
        OPENMODERATE_OCR: "true",
        OPENMODERATE_OCR_VIDEO: "false",
        OPENMODERATE_OCR_LANG: "spa+eng",
        // No leer cookies de Chrome bajo PM2 (bloqueo de BD); usa cookies.txt si hace falta.
        OPENMODERATE_YTDLP_COOKIES_FROM_BROWSER: "",
        OPENMODERATE_YTDLP_COOKIES_FILE: "",
      },
    },
  ],
};