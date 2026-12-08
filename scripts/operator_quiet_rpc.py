"""Local empty-chain RPC for the disposable operator benchmark."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json


def reply(chain, request):
    method = request.get("method")
    result = {"eth_chainId": hex(chain), "net_version": str(chain),
              "eth_blockNumber": "0x1", "eth_getBalance": "0x0",
              "eth_getTransactionCount": "0x0", "eth_getCode": "0x",
              "eth_call": "0x" + "0" * 64, "eth_gasPrice": "0x3b9aca00",
              "eth_maxPriorityFeePerGas": "0x3b9aca00", "eth_getLogs": [],
              "eth_getTransactionReceipt": None}.get(method)
    out = dict(jsonrpc="2.0", id=request.get("id"))
    if method in {"eth_getTransactionReceipt"} or result is not None:
        out["result"] = result
    else:
        out["error"] = dict(code=-32601, message="empty fixture supports reads only")
    return out


class Rpc(BaseHTTPRequestHandler):
    def do_POST(self):
        chain = int(self.path.strip("/"))
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        response = [reply(chain, row) for row in request] if isinstance(request, list) else reply(chain, request)
        data = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    ThreadingHTTPServer(("127.0.0.1", args.port), Rpc).serve_forever()
