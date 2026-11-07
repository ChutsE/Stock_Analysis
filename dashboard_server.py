"""Serve a generated dashboard on the local network using only Python's stdlib."""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


def serve_dashboard(output_path, host="0.0.0.0", port=8000):
    dashboard = Path(output_path).resolve()
    if not dashboard.is_file():
        raise FileNotFoundError(f"Dashboard not found: {dashboard}")

    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_dashboard()

        def do_HEAD(self):
            self.send_dashboard(head_only=True)

        def send_dashboard(self, head_only=False):
            if urlsplit(self.path).path not in ("/", "/" + dashboard.name):
                self.send_error(404)
                return
            try:
                content = dashboard.read_bytes()
            except OSError:
                self.send_error(503, "Dashboard unavailable")
                return
            version = hashlib.sha256(content).hexdigest()
            refresh_script = b'''<script>
const dashboardVersion = "VERSION";
setInterval(async () => {
  try {
    const response = await fetch(location.pathname, {method: 'HEAD', cache: 'no-store'});
    if (response.ok && response.headers.get('ETag') !== dashboardVersion) location.reload();
  } catch (_) {}
}, 60000);
</script>'''.replace(b"VERSION", version.encode())
            content = content.replace(b"</body>", refresh_script + b"</body>")
            self.send_response(200)
            self.send_header("ETag", version)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                self.wfile.write(content)

    with ThreadingHTTPServer((host, port), DashboardHandler) as server:
        actual_port = server.server_address[1]
        print(f"Dashboard: http://localhost:{actual_port}/", flush=True)
        print(f"Listening on {host}:{actual_port}. From another device use this computer's LAN IP.", flush=True)
        print("Press Ctrl+C to stop. Reload the page after regenerating the dashboard.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nDashboard server stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dashboard-output", type=Path, default=Path("data/dashboard/stock_dashboard.html"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        serve_dashboard(args.dashboard_output, args.host, args.port)
    except OSError as error:
        parser.exit(1, f"Error: {error}\n")
