#!/usr/bin/env python3
"""
Simple HTTP server for SAP Frontend
Serves static files on http://localhost:3000
"""
import http.server
import socketserver
import os
from pathlib import Path

PORT = 3000
FRONTEND_DIR = Path(__file__).parent

class MyHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def end_headers(self):
        # Add CORS headers to allow API calls to localhost:8000
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')
        super().end_headers()

    def do_GET(self):
        # Serve index.html for SPA routing
        if self.path == '/' or not os.path.exists(os.path.join(str(FRONTEND_DIR), self.path.lstrip('/'))):
            if not self.path.startswith('/.') and '.' not in self.path.split('/')[-1]:
                self.path = '/index.html'
        super().do_GET()

def run_server():
    os.chdir(str(FRONTEND_DIR))
    with socketserver.TCPServer(("", PORT), MyHTTPRequestHandler) as httpd:
        print(f"╔════════════════════════════════════════════════════════════════════╗")
        print(f"║ SAP Frontend Server                                                 ║")
        print(f"╚════════════════════════════════════════════════════════════════════╝")
        print(f"")
        print(f"Frontend available at:  http://localhost:{PORT}")
        print(f"Backend API:            http://localhost:8000")
        print(f"API Docs:              http://localhost:8000/docs")
        print(f"")
        print(f"Press Ctrl+C to stop the server")
        print(f"")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n\nServer stopped.")

if __name__ == "__main__":
    run_server()
