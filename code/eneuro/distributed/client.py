"""One-request TCP client for the local parameter server."""

import json
import socket

from .._nvtx import nvtx_annotate, nvtx_range
from .protocol import send_message, recv_message


class PSClient:
    def __init__(self, host, port, timeout):
        self.host, self.port, self.timeout = host, port, timeout
        self.connection = None

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @nvtx_annotate("distributed/ps_request")
    def request(self, message, arrays=None):
        try:
            if self.connection is None:
                self.connection = socket.create_connection((self.host, self.port), timeout=self.timeout)
                self.connection.settimeout(self.timeout)
            if message.get('type') == 'RESULT':
                message = dict(message, optimizer_payload=True)
            with nvtx_range("distributed/ps_send"):
                sent = send_message(self.connection, message, arrays)
            with nvtx_range("distributed/ps_wait_reply"):
                reply, values, received = recv_message(self.connection)
        except (OSError, ValueError, ConnectionError):
            self.close()
            raise
        if reply.get('type') == 'ERROR':
            raise RuntimeError(reply.get('message', 'parameter server error'))
        if reply.get('type') == 'RESULT' and 'optimizer_payload_key' in reply:
            optimizer_bytes = values.pop(reply.pop('optimizer_payload_key'))
            reply['optimizer_state'] = json.loads(optimizer_bytes.tobytes())
        return reply, values, sent, received
