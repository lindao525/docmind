"""Owned loopback TCP cut switch; no protocol parsing, TLS termination or backend control."""

import math
import select
import socket
import threading
from time import monotonic
from urllib.parse import urlsplit, urlunsplit

LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})


def replace_port(value, port):
    """Keep hostname/SNI, credentials, path and TLS scheme unchanged."""
    parsed = urlsplit(value)
    if parsed.hostname not in LOOPBACK or not 1 <= port <= 65535:
        raise ValueError("Fault proxy requires a loopback URL and valid port")
    authority = parsed.netloc
    hostpart = authority.rsplit("@", 1)[-1]
    host = "[::1]" if parsed.hostname == "::1" else parsed.hostname
    userinfo = authority[: -len(hostpart)]
    return urlunsplit(parsed._replace(netloc=f"{userinfo}{host}:{port}"))


class TCPFaultProxy:
    """Own one ephemeral IPv4 listener, cut existing pairs, recover the same port.

    A fault accepts then immediately closes new sockets, causing bounded EOF/reset
    rather than a blackhole. Backend connect and forwarding writes are bounded.
    No bytes, credentials or backend errors are retained in diagnostics.
    """

    def __init__(self, host, port, *, timeout=2.0):
        if host not in LOOPBACK or type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Backend must be a loopback TCP endpoint")
        if not math.isfinite(timeout) or not 0 < timeout <= 5:
            raise ValueError("Proxy I/O timeout must be finite and <=5 seconds")
        self.backend = (host, port)
        self.timeout = timeout
        self.lock = threading.RLock()
        self.stopped = threading.Event()
        self.faulted = False
        self.epoch = 0
        self.pairs = set()
        self.threads = set()
        self.stats = dict(accepted=0, rejected=0, connected=0, cut_pairs=0)
        self.listener = None

    @property
    def port(self):
        if self.listener is None:
            raise RuntimeError("Proxy is not started")
        return self.listener.getsockname()[1]

    @staticmethod
    def _close(sock):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        sock.close()

    def __enter__(self):
        if self.listener is not None:
            raise RuntimeError("Proxy cannot be started twice")
        ipv6 = self.backend[0] == "::1"
        self.listener = socket.socket(
            socket.AF_INET6 if ipv6 else socket.AF_INET, socket.SOCK_STREAM
        )
        self.listener.bind(("::1" if ipv6 else "127.0.0.1", 0))
        self.listener.listen(16)
        self.listener.settimeout(0.1)
        self.acceptor = threading.Thread(target=self._accept, name="l25-proxy-accept", daemon=True)
        self.acceptor.start()
        return self

    def _accept(self):
        while not self.stopped.is_set():
            try:
                client, _ = self.listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with self.lock:
                self.stats["accepted"] += 1
                if self.faulted or self.stopped.is_set():
                    self.stats["rejected"] += 1
                    self._close(client)
                    continue
                epoch = self.epoch
                thread = threading.Thread(
                    target=self._forward, args=(client, epoch), name="l25-proxy-pair", daemon=True
                )
                self.threads.add(thread)
                thread.start()

    def _forward(self, client, epoch):
        upstream = None
        pair = None
        try:
            upstream = socket.create_connection(self.backend, timeout=self.timeout)
            # This lab cuts connectivity; it does not intentionally add Nagle/ACK latency.
            client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            upstream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            client.settimeout(self.timeout)
            upstream.settimeout(self.timeout)
            pair = (client, upstream)
            with self.lock:
                if self.faulted or self.stopped.is_set() or self.epoch != epoch:
                    return
                self.pairs.add(pair)
                self.stats["connected"] += 1
            while not self.stopped.is_set():
                ready, _, _ = select.select(pair, (), (), 0.1)
                for source in ready:
                    part = source.recv(65536)
                    if not part:
                        return
                    (upstream if source is client else client).sendall(part)
        except (OSError, ValueError):
            pass
        finally:
            self._close(client)
            if upstream is not None:
                self._close(upstream)
            with self.lock:
                self.pairs.discard(pair)
                self.threads.discard(threading.current_thread())

    def arm(self):
        with self.lock:
            self.epoch += 1
            self.faulted = True
            pairs = tuple(self.pairs)
            self.stats["cut_pairs"] += len(pairs)
            for pair in pairs:
                for sock in pair:
                    self._close(sock)

    def recover(self):
        with self.lock:
            self.faulted = False

    def snapshot(self):
        with self.lock:
            return {
                **self.stats,
                "faulted": self.faulted,
                "active_pairs": len(self.pairs),
                "active_workers": len(self.threads),
            }

    def close(self, deadline=6.0):
        self.stopped.set()
        self.arm()
        if self.listener is None:
            return
        self.listener.close()
        end = monotonic() + deadline
        self.acceptor.join(max(0, end - monotonic()))
        with self.lock:
            threads = tuple(self.threads)
        for thread in threads:
            thread.join(max(0, end - monotonic()))
        if self.acceptor.is_alive() or any(thread.is_alive() for thread in threads):
            raise RuntimeError("Actual fault proxy workers did not drain")

    def __exit__(self, *args):
        self.close()
