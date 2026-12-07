#!/usr/bin/env python3
"""Local HTTPS traffic fingerprint collector with optional random padding defense.

Starts a local multi-endpoint HTTPS server backed by an automatically generated
(or reused) self-signed X.509 certificate in ``certs/``, drives 6 distinct
HTTPS traffic patterns over loopback through a transparent TCP/TLS wire tap,
and exports packet length, direction, inter-arrival time, and class metadata
to a compressed ``.npz`` archive with zero external network dependencies.
"""

from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import os
import socket
import ssl
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

import numpy as np

LABEL_NAMES: list[str] = [
    "json_probe",
    "static_asset",
    "chunked_stream",
    "large_download",
    "high_freq_rpc",
    "mixed_multipart",
]

ETHERNET_MSS: int = 1460
TLS_CONTENT_TYPES: set[int] = {20, 21, 22, 23}


def ensure_self_signed_cert(cert_dir: str | Path = "certs") -> tuple[Path, Path]:
    """Generate or reuse a local self-signed TLS certificate and private key."""
    cert_dir_path = Path(cert_dir)
    cert_dir_path.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir_path / "server.crt"
    key_path = cert_dir_path / "server.key"

    if cert_path.exists() and key_path.exists() and cert_path.stat().st_size > 0 and key_path.stat().st_size > 0:
        print(f"[Cert] Reusing existing certificate: {cert_path}")
        return cert_path, key_path

    print(f"[Cert] Generating self-signed TLS certificate in: {cert_dir_path}")
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = issuer = x509.Name(
            [
                x509.NameAttribute(NameOID.COUNTRY_NAME, "CN"),
                x509.NameAttribute(NameOID.ORGANIZATION_NAME, "TLSFingerprintCNNLab"),
                x509.NameAttribute(NameOID.COMMON_NAME, "localhost"),
            ]
        )
        now = datetime.now(timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(issuer)
            .public_key(private_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(days=365))
            .add_extension(
                x509.SubjectAlternativeName(
                    [
                        x509.DNSName("localhost"),
                        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
                    ]
                ),
                critical=False,
            )
            .sign(private_key, hashes.SHA256())
        )

        key_path.write_bytes(
            private_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        return cert_path, key_path
    except ImportError:
        pass

    cmd = [
        "openssl",
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
        "-days",
        "365",
        "-subj",
        "/CN=localhost",
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "Unable to generate TLS certificate: install `cryptography` "
            "(`pip install cryptography`) or ensure `openssl` is in PATH."
        ) from exc

    return cert_path, key_path


class TrafficServerState:
    """Thread-safe configuration state shared with HTTPS request handlers."""

    def __init__(self, padding_enabled: bool, seed: int = 42) -> None:
        self.padding_enabled = padding_enabled
        self._lock = threading.Lock()
        self._rng = np.random.default_rng(seed)
        # Pre-generate deterministic pseudo-random byte pool for fast slicing
        self._byte_pool = self._rng.bytes(131072)

    def randint(self, low: int, high: int) -> int:
        with self._lock:
            return int(self._rng.integers(low, high + 1))

    def uniform(self, low: float, high: float) -> float:
        with self._lock:
            return float(self._rng.uniform(low, high))

    def random_bytes(self, length: int) -> bytes:
        if length <= 0:
            return b""
        with self._lock:
            offset = int(self._rng.integers(0, max(1, len(self._byte_pool) - min(length, 65536))))
        if length <= 65536:
            return self._byte_pool[offset : offset + length]
        repeats, rem = divmod(length, 65536)
        return self._byte_pool[:65536] * repeats + self._byte_pool[:rem]

    def random_ascii_pad(self, length: int) -> bytes:
        if length <= 0:
            return b""
        alphabet = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        raw = self.random_bytes(length)
        arr = np.frombuffer(raw, dtype=np.uint8) % len(alphabet)
        palette = np.frombuffer(alphabet, dtype=np.uint8)
        return palette[arr].tobytes()


def make_handler_class(state: TrafficServerState) -> type[BaseHTTPRequestHandler]:
    """Build a silent HTTP/1.1 request handler serving 6 distinct traffic profiles."""

    class TrafficHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _write_blocks(self, payload: bytes, split_padding_writes: bool = False) -> None:
            """Write response body either contiguously or across random flushed blocks."""
            if not payload:
                return
            if not split_padding_writes or len(payload) <= 1024:
                self.wfile.write(payload)
                self.wfile.flush()
                return

            num_slices = state.randint(2, 6)
            idx = 0
            remaining_slices = num_slices
            total = len(payload)
            while idx < total:
                if remaining_slices <= 1 or total - idx <= 512:
                    piece = payload[idx:]
                    idx = total
                else:
                    max_step = max(513, (total - idx) // remaining_slices * 2)
                    step = state.randint(384, min(total - idx, max_step))
                    piece = payload[idx : idx + step]
                    idx += step
                self.wfile.write(piece)
                self.wfile.flush()
                remaining_slices -= 1
                if idx < total and state.uniform(0.0, 1.0) < 0.45:
                    time.sleep(state.uniform(0.0005, 0.0018))

        def _send_fixed_response(
            self,
            body: bytes,
            content_type: str = "application/octet-stream",
            keep_alive: bool = False,
            split_writes: bool = False,
        ) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive" if keep_alive else "close")
            self.end_headers()
            self._write_blocks(body, split_padding_writes=split_writes)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            keep_alive = self.headers.get("Connection", "").lower() == "keep-alive"

            # Class 0: Small JSON probe
            if parsed.path == "/api/v1/probe":
                node_id = qs.get("node", ["edge-0"])[0]
                data_obj: dict[str, object] = {
                    "status": "healthy",
                    "node": node_id,
                    "latency_us": state.randint(80, 950),
                    "metrics": [state.randint(1, 100) for _ in range(state.randint(3, 10))],
                }
                if state.padding_enabled:
                    pad_len = state.randint(3584, 24576)
                    data_obj["_pad"] = state.random_ascii_pad(pad_len).decode("ascii")
                body = json.dumps(data_obj).encode("utf-8")
                self._send_fixed_response(
                    body,
                    content_type="application/json",
                    keep_alive=keep_alive,
                    split_writes=state.padding_enabled,
                )
                return

            # Class 1: Medium static asset block
            if parsed.path == "/static/bundle.js":
                base_len = state.randint(6144, 11264)
                header = b"/* static bundle module */\nexport const DATA = '"
                body = header + state.random_ascii_pad(base_len) + b"';\n"
                if state.padding_enabled:
                    pad_len = state.randint(3072, 22528)
                    body += b"/* pad:" + state.random_ascii_pad(pad_len) + b" */\n"
                self._send_fixed_response(
                    body,
                    content_type="application/javascript",
                    keep_alive=keep_alive,
                    split_writes=state.padding_enabled,
                )
                return

            # Class 2: Chunked streaming response
            if parsed.path == "/stream/events":
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()

                num_chunks = state.randint(6, 10)
                for seq_idx in range(num_chunks):
                    item_len = state.randint(280, 820)
                    payload = (
                        f'{{"seq":{seq_idx},"blob":"'.encode("ascii")
                        + state.random_ascii_pad(item_len)
                        + b'"'
                    )
                    if state.padding_enabled:
                        pad_len = state.randint(512, 3840)
                        payload += b',"pad":"' + state.random_ascii_pad(pad_len) + b'"'
                    payload += b"}\n"
                    frame = f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n"
                    self.wfile.write(frame)
                    self.wfile.flush()
                    if seq_idx + 1 < num_chunks:
                        time.sleep(state.uniform(0.0012, 0.0024))

                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return

            # Class 3: Large binary file download
            if parsed.path == "/download/archive.bin":
                base_len = state.randint(32768, 49152)
                total_len = base_len + (state.randint(2048, 18432) if state.padding_enabled else 0)
                body = state.random_bytes(total_len)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()

                if state.padding_enabled:
                    self._write_blocks(body, split_padding_writes=True)
                else:
                    block = 16384
                    for offset in range(0, len(body), block):
                        self.wfile.write(body[offset : offset + block])
                    self.wfile.flush()
                return

            self._send_fixed_response(b'{"error":"not_found"}', content_type="application/json")

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            req_len = int(self.headers.get("Content-Length", "0"))
            if req_len > 0:
                _ = self.rfile.read(req_len)
            keep_alive = self.headers.get("Connection", "").lower() == "keep-alive"

            # Class 4: High-frequency short RPC interaction
            if parsed.path == "/rpc/session":
                resp_obj: dict[str, object] = {
                    "ok": True,
                    "tok": state.random_ascii_pad(state.randint(64, 240)).decode("ascii"),
                    "ack_bytes": req_len,
                }
                if state.padding_enabled:
                    pad_len = state.randint(1536, 6144)
                    resp_obj["_pad"] = state.random_ascii_pad(pad_len).decode("ascii")
                body = json.dumps(resp_obj).encode("utf-8")
                self._send_fixed_response(
                    body,
                    content_type="application/json",
                    keep_alive=keep_alive,
                    split_writes=state.padding_enabled,
                )
                return

            # Class 5 (Stage 1): Mixed multi-stage composite payload
            if parsed.path == "/content/composite":
                meta_part = (
                    b"--BOUNDARY\r\nContent-Type: application/json\r\n\r\n"
                    + b'{"manifest":"'
                    + state.random_ascii_pad(state.randint(360, 780))
                    + b'"}\r\n'
                )
                media_len = state.randint(9216, 15872)
                media_part = (
                    b"--BOUNDARY\r\nContent-Type: application/octet-stream\r\n\r\n"
                    + state.random_bytes(media_len)
                    + b"\r\n--BOUNDARY--\r\n"
                )
                pad_part = (
                    state.random_bytes(state.randint(3072, 18432)) if state.padding_enabled else b""
                )
                total_len = len(meta_part) + len(media_part) + len(pad_part)

                self.send_response(200)
                self.send_header("Content-Type", "multipart/mixed; boundary=BOUNDARY")
                self.send_header("Content-Length", str(total_len))
                self.send_header("Connection", "keep-alive" if keep_alive else "close")
                self.end_headers()

                self.wfile.write(meta_part)
                self.wfile.flush()
                time.sleep(state.uniform(0.0018, 0.0032))
                self._write_blocks(media_part + pad_part, split_padding_writes=state.padding_enabled)
                return

            # Class 5 (Stage 2): Composite trailing acknowledgement
            if parsed.path == "/content/ack":
                ack_body = (
                    b'{"committed":true,"digest":"'
                    + state.random_ascii_pad(state.randint(120, 320))
                    + (
                        b'","pad":"' + state.random_ascii_pad(state.randint(2048, 12288))
                        if state.padding_enabled
                        else b""
                    )
                    + b'"}'
                )
                self._send_fixed_response(
                    ack_body,
                    content_type="application/json",
                    keep_alive=keep_alive,
                    split_writes=state.padding_enabled,
                )
                return

            self._send_fixed_response(b'{"error":"not_found"}', content_type="application/json")

    return TrafficHandler


def _segment_tls_wire_bytes(buf: bytearray) -> list[int]:
    """Extract complete TLS wire records from ``buf`` and segment at Ethernet MSS.

    Falls back cleanly to raw buffer segmentation if non-record framing occurs.
    """
    packet_sizes: list[int] = []
    while len(buf) >= 5:
        content_type = buf[0]
        ver_major = buf[1]
        rec_len = (buf[3] << 8) | buf[4]
        if content_type in TLS_CONTENT_TYPES and ver_major == 3 and 0 < rec_len <= 18432:
            wire_len = 5 + rec_len
            if len(buf) < wire_len:
                break
            del buf[:wire_len]
            rem = wire_len
            while rem > 0:
                seg = min(rem, ETHERNET_MSS)
                packet_sizes.append(seg)
                rem -= seg
        else:
            raw_len = len(buf)
            buf.clear()
            rem = raw_len
            while rem > 0:
                seg = min(rem, ETHERNET_MSS)
                packet_sizes.append(seg)
                rem -= seg
            break
    return packet_sizes


def capture_single_tls_flow(
    https_port: int,
    client_ssl_ctx: ssl.SSLContext,
    workload_fn: Callable[[http.client.HTTPSConnection], None],
) -> tuple[list[int], list[int], list[float]]:
    """Execute one HTTPS client workload through an isolated TCP wire tap."""
    events: list[tuple[float, int, int]] = []
    events_lock = threading.Lock()

    tap_listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tap_listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    tap_listener.bind(("127.0.0.1", 0))
    tap_listener.listen(1)
    tap_listener.settimeout(10.0)
    tap_port = tap_listener.getsockname()[1]

    relay_done = threading.Event()
    relay_errors: list[BaseException] = []

    def pump(src: socket.socket, dst: socket.socket, direction: int) -> None:
        buf = bytearray()
        try:
            while True:
                data = src.recv(16384)
                if not data:
                    break
                ts = time.perf_counter()
                dst.sendall(data)
                buf.extend(data)
                seg_sizes = _segment_tls_wire_bytes(buf)
                if seg_sizes:
                    with events_lock:
                        for idx, seg_len in enumerate(seg_sizes):
                            events.append((ts + idx * 1e-6, seg_len, direction))
            if buf:
                ts = time.perf_counter()
                rem = len(buf)
                buf.clear()
                with events_lock:
                    idx = 0
                    while rem > 0:
                        seg = min(rem, ETHERNET_MSS)
                        events.append((ts + idx * 1e-6, seg, direction))
                        rem -= seg
                        idx += 1
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def relay_coordinator() -> None:
        client_sock: socket.socket | None = None
        server_sock: socket.socket | None = None
        try:
            client_sock, _ = tap_listener.accept()
            client_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            client_sock.settimeout(10.0)

            server_sock = socket.create_connection(("127.0.0.1", https_port), timeout=10.0)
            server_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            # Client -> Server is outbound (-1); Server -> Client is inbound (+1)
            t_out = threading.Thread(target=pump, args=(client_sock, server_sock, -1), daemon=True)
            t_in = threading.Thread(target=pump, args=(server_sock, client_sock, +1), daemon=True)
            t_out.start()
            t_in.start()
            t_out.join(timeout=10.0)
            t_in.join(timeout=10.0)
        except BaseException as exc:  # noqa: BLE001
            relay_errors.append(exc)
        finally:
            for s in (client_sock, server_sock, tap_listener):
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass
            relay_done.set()

    coord_thread = threading.Thread(target=relay_coordinator, daemon=True)
    coord_thread.start()

    raw_conn: socket.socket | None = None
    tls_conn: ssl.SSLSocket | None = None
    try:
        raw_conn = socket.create_connection(("127.0.0.1", tap_port), timeout=10.0)
        raw_conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        tls_conn = client_ssl_ctx.wrap_socket(raw_conn, server_hostname="localhost")

        https_conn = http.client.HTTPSConnection("localhost", tap_port, timeout=10.0, context=client_ssl_ctx)
        https_conn.sock = tls_conn
        workload_fn(https_conn)
        https_conn.close()
    finally:
        if tls_conn is not None:
            try:
                tls_conn.close()
            except OSError:
                pass
        elif raw_conn is not None:
            try:
                raw_conn.close()
            except OSError:
                pass
        relay_done.wait(timeout=10.0)
        coord_thread.join(timeout=2.0)

    if relay_errors:
        raise RuntimeError(f"TLS tap relay failed: {relay_errors[0]}") from relay_errors[0]

    events.sort(key=lambda item: item[0])
    lengths = [item[1] for item in events]
    directions = [item[2] for item in events]
    iats: list[float] = []
    for i, item in enumerate(events):
        if i == 0:
            iats.append(0.0)
        else:
            iats.append(max(0.0, item[0] - events[i - 1][0]))

    return lengths, directions, iats


def run_client_workload(
    class_id: int,
    sample_idx: int,
    rng: np.random.Generator,
    conn: http.client.HTTPSConnection,
) -> None:
    """Trigger one of the 6 HTTPS business endpoints over ``conn``."""
    headers_base = {"User-Agent": f"TLSFingerprintClient/1.0 (sample={sample_idx})"}

    if class_id == 0:  # json_probe
        token = int(rng.integers(1000, 999999))
        conn.request(
            "GET",
            f"/api/v1/probe?node=edge-{sample_idx % 16}&nonce={token}",
            headers={**headers_base, "Connection": "close"},
        )
        resp = conn.getresponse()
        _ = resp.read()

    elif class_id == 1:  # static_asset
        ver = int(rng.integers(100, 9999))
        conn.request(
            "GET",
            f"/static/bundle.js?v={ver}&theme=compact",
            headers={**headers_base, "Accept-Encoding": "identity", "Connection": "close"},
        )
        resp = conn.getresponse()
        _ = resp.read()

    elif class_id == 2:  # chunked_stream
        topic = f"telemetry-{sample_idx % 8}"
        conn.request(
            "GET",
            f"/stream/events?topic={topic}",
            headers={**headers_base, "Accept": "application/x-ndjson", "Connection": "close"},
        )
        resp = conn.getresponse()
        _ = resp.read()

    elif class_id == 3:  # large_download
        part_id = int(rng.integers(1, 500))
        conn.request(
            "GET",
            f"/download/archive.bin?part={part_id}",
            headers={**headers_base, "Connection": "close"},
        )
        resp = conn.getresponse()
        _ = resp.read()

    elif class_id == 4:  # high_freq_rpc (multi-turn keep-alive over one TLS session)
        num_turns = int(rng.integers(4, 7))
        for turn in range(num_turns):
            is_last = turn == (num_turns - 1)
            payload_len = int(rng.integers(96, 360))
            req_body = json.dumps(
                {
                    "turn": turn,
                    "op": "sync_state",
                    "payload": "x" * payload_len,
                }
            ).encode("utf-8")
            conn.request(
                "POST",
                "/rpc/session",
                body=req_body,
                headers={
                    **headers_base,
                    "Content-Type": "application/json",
                    "Content-Length": str(len(req_body)),
                    "Connection": "close" if is_last else "keep-alive",
                },
            )
            resp = conn.getresponse()
            _ = resp.read()
            if not is_last:
                time.sleep(float(rng.uniform(0.0008, 0.0018)))

    elif class_id == 5:  # mixed_multipart (upload + multipart response + trailing ack)
        upload_len = int(rng.integers(520, 1360))
        upload_body = json.dumps(
            {
                "scene": sample_idx,
                "query_blob": "q" * upload_len,
            }
        ).encode("utf-8")
        conn.request(
            "POST",
            "/content/composite",
            body=upload_body,
            headers={
                **headers_base,
                "Content-Type": "application/json",
                "Content-Length": str(len(upload_body)),
                "Connection": "keep-alive",
            },
        )
        resp1 = conn.getresponse()
        _ = resp1.read()

        time.sleep(float(rng.uniform(0.0008, 0.0018)))
        ack_body = json.dumps({"ack_scene": sample_idx, "note": "a" * int(rng.integers(80, 260))}).encode("utf-8")
        conn.request(
            "POST",
            "/content/ack",
            body=ack_body,
            headers={
                **headers_base,
                "Content-Type": "application/json",
                "Content-Length": str(len(ack_body)),
                "Connection": "close",
            },
        )
        resp2 = conn.getresponse()
        _ = resp2.read()
    else:
        raise ValueError(f"Unsupported class_id: {class_id}")


def collect_dataset(
    samples_per_class: int = 120,
    padding: bool = False,
    out_path: str | Path = "data/unpadded.npz",
    cert_dir: str | Path = "certs",
    max_seq_cap: int = 512,
    seed: int = 42,
) -> Path:
    """Start local HTTPS server, collect TLS packet sequences, and save to ``.npz``."""
    if samples_per_class <= 0:
        raise ValueError("--samples-per-class must be a positive integer.")

    cert_path, key_path = ensure_self_signed_cert(cert_dir)

    server_ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ssl_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))

    client_ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client_ssl_ctx.load_verify_locations(cafile=str(cert_path))
    client_ssl_ctx.check_hostname = True
    client_ssl_ctx.verify_mode = ssl.CERT_REQUIRED

    state = TrafficServerState(padding_enabled=padding, seed=seed)
    handler_cls = make_handler_class(state)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    httpd.daemon_threads = True
    httpd.socket = server_ssl_ctx.wrap_socket(httpd.socket, server_side=True)
    https_port = httpd.server_address[1]

    server_thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    server_thread.start()

    mode_str = "RANDOM PADDING DEFENSE" if padding else "UNPADDED BASELINE"
    print(f"[Collector] Local HTTPS server listening on https://127.0.0.1:{https_port} ({mode_str})")
    print(f"[Collector] Collecting {samples_per_class} samples x {len(LABEL_NAMES)} classes...")

    client_rng = np.random.default_rng(seed + 1009)
    raw_lengths: list[list[int]] = []
    raw_dirs: list[list[int]] = []
    raw_iats: list[list[float]] = []
    labels: list[int] = []

    t_start = time.perf_counter()
    try:
        for class_id, class_name in enumerate(LABEL_NAMES):
            class_byte_totals: list[int] = []
            class_pkt_counts: list[int] = []

            for sample_idx in range(samples_per_class):
                lengths, dirs, iats = capture_single_tls_flow(
                    https_port=https_port,
                    client_ssl_ctx=client_ssl_ctx,
                    workload_fn=lambda conn, cid=class_id, sidx=sample_idx: run_client_workload(
                        cid, sidx, client_rng, conn
                    ),
                )
                raw_lengths.append(lengths)
                raw_dirs.append(dirs)
                raw_iats.append(iats)
                labels.append(class_id)
                class_byte_totals.append(int(sum(lengths)))
                class_pkt_counts.append(len(lengths))

            avg_bytes = float(np.mean(class_byte_totals))
            avg_pkts = float(np.mean(class_pkt_counts))
            print(
                f"  - [{class_id}] {class_name:<16s} | "
                f"samples={len(class_byte_totals):4d} | "
                f"avg_pkts={avg_pkts:6.1f} | "
                f"avg_bytes={avg_bytes:9.1f} B"
            )
    finally:
        httpd.shutdown()
        httpd.server_close()
        server_thread.join(timeout=3.0)

    total_samples = len(labels)
    observed_max = max((len(seq) for seq in raw_lengths), default=1)
    max_seq = max(1, min(max_seq_cap, observed_max))

    X_len = np.zeros((total_samples, max_seq), dtype=np.float32)
    X_dir = np.zeros((total_samples, max_seq), dtype=np.int8)
    X_iat = np.zeros((total_samples, max_seq), dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    label_names_arr = np.asarray(LABEL_NAMES, dtype="U32")

    for i in range(total_samples):
        k = min(len(raw_lengths[i]), max_seq)
        if k > 0:
            X_len[i, :k] = np.asarray(raw_lengths[i][:k], dtype=np.float32)
            X_dir[i, :k] = np.asarray(raw_dirs[i][:k], dtype=np.int8)
            X_iat[i, :k] = np.asarray(raw_iats[i][:k], dtype=np.float32)

    out_file = Path(out_path)
    if out_file.parent and str(out_file.parent) != ".":
        os.makedirs(out_file.parent, exist_ok=True)

    np.savez_compressed(
        out_file,
        X_len=X_len,
        X_dir=X_dir,
        X_iat=X_iat,
        y=y,
        label_names=label_names_arr,
    )

    elapsed = time.perf_counter() - t_start
    overall_avg_bytes = float(X_len.sum(axis=1).mean())
    print("-" * 74)
    print(
        f"[Collector] Done in {elapsed:.2f}s -> Saved: {out_file} | "
        f"shape=({total_samples}, {max_seq}) | overall_avg_bytes={overall_avg_bytes:.1f} B"
    )
    return out_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect local HTTPS TLS traffic traces with optional random response padding."
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=120,
        help="Number of TLS flows to collect for each of the 6 HTTPS endpoints (default: 120).",
    )
    parser.add_argument(
        "--padding",
        action="store_true",
        help="Enable random-length response body padding defense on the local HTTPS server.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/unpadded.npz",
        help="Output .npz file path (default: data/unpadded.npz).",
    )
    parser.add_argument(
        "--cert-dir",
        type=str,
        default="certs",
        help="Directory to store/reuse self-signed certificate and key (default: certs).",
    )
    parser.add_argument(
        "--max-seq",
        type=int,
        default=512,
        help="Maximum packet sequence cap stored in .npz (default: 512).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible traffic generation (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    collect_dataset(
        samples_per_class=cli_args.samples_per_class,
        padding=cli_args.padding,
        out_path=cli_args.out,
        cert_dir=cli_args.cert_dir,
        max_seq_cap=cli_args.max_seq,
        seed=cli_args.seed,
    )
