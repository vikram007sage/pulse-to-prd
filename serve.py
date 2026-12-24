"""Run the web app on localhost without Vercel."""
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from api.pulse import handler

class Local(SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path != '/api/pulse':
            return self.send_error(404)
        handler.do_POST(self)

if __name__ == '__main__':
    os.chdir(Path(__file__).parent/'web')
    ThreadingHTTPServer(('127.0.0.1',8765), Local).serve_forever()
