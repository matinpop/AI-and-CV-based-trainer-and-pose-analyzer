"""Auto-discovery and low-latency MJPEG streaming for Android 'IP Webcam' cameras.

Supports:
1. Optional `SECOND_CAMERA` environment variable override (URL, bare IP, device index,
   video file path, `simulate`, or `off`/`none` to disable).
2. Fast concurrent local-subnet discovery on port 8080 (prioritizing ARP neighbors,
   then scanning active local `/24` Wi-Fi/LAN subnets) with HTTP verification for
   Android IP Webcam (`/video`, `/videofeed`, `/status.json`).
3. Timeout-safe HTTP MJPEG reader with zero-lag latest-frame extraction so dropped
   Wi-Fi connections never stall the primary laptop webcam pipeline.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import logging
import os
import re
import socket
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Set, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_IP_WEBCAM_PORT = 8080
_IPV4_RE = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b")
_BARE_HOST_PORT_RE = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){3})(?::(\d{1,5}))?$")


def parse_second_camera_config(
    override: Optional[str] = None,
) -> Tuple[str, Optional[str | int]]:
    """Parse `SECOND_CAMERA` override into `(mode, target)`.

    Returns one of:
        ("auto", None)        -> Auto-discover Android IP Webcam on local subnet port 8080
        ("disabled", None)    -> Explicitly disable secondary camera (single-camera mode)
        ("simulate", None)    -> Simulated side-view biomechanical studio camera
        ("device", int)       -> Local OpenCV camera index (e.g., USB secondary webcam)
        ("url", str)          -> Normalized HTTP/HTTPS IP Webcam stream URL
        ("capture", str)      -> RTSP URL or local video file path via cv2.VideoCapture
    """
    raw = override if override is not None else os.environ.get("SECOND_CAMERA", "")
    val = raw.strip()

    if not val or val.lower() == "auto":
        return "auto", None

    low = val.lower()
    if low in ("off", "none", "disabled", "false", "no"):
        return "disabled", None

    if low in ("simulate", "sim", "studio"):
        return "simulate", None

    if val.isdigit():
        return "device", int(val)

    # Bare IPv4 or IPv4:port -> normalize to Android IP Webcam /video endpoint
    m = _BARE_HOST_PORT_RE.match(val)
    if m:
        ip_str = m.group(1)
        port_str = m.group(2) or str(DEFAULT_IP_WEBCAM_PORT)
        return "url", f"http://{ip_str}:{port_str}/video"

    if low.startswith(("http://", "https://")):
        parsed = urlparse(val)
        if not parsed.path or parsed.path == "/":
            trimmed = val.rstrip("/")
            return "url", f"{trimmed}/video"
        return "url", val

    if low.startswith(("rtsp://", "rtsps://")) or Path(val).exists():
        return "capture", val

    # Treat any other host/url string as an OpenCV capture source
    return "capture", val


def _is_usable_lan_ipv4(ip_str: str) -> bool:
    try:
        addr = ipaddress.IPv4Address(ip_str)
    except ValueError:
        return False
    if addr.is_loopback or addr.is_link_local or addr.is_multicast or addr.is_unspecified:
        return False
    return addr.is_private


def get_local_lan_ips() -> List[str]:
    """Discover local private IPv4 addresses assigned to active network interfaces."""
    found: List[str] = []
    seen: Set[str] = set()

    def _add(ip: str) -> None:
        if ip not in seen and _is_usable_lan_ipv4(ip):
            seen.add(ip)
            found.append(ip)

    # 1. Primary outbound interface IP via UDP routing lookup (sends no network packets)
    for probe_target in ("8.8.8.8", "1.1.1.1", "192.168.1.1"):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.settimeout(0.2)
            sock.connect((probe_target, 80))
            _add(sock.getsockname()[0])
            break
        except OSError:
            continue
        finally:
            sock.close()

    # 2. All IPv4 addresses bound to local hostname (covers multi-NIC / Wi-Fi + Ethernet)
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            _add(info[4][0])
    except OSError:
        pass

    return found


def get_arp_neighbors(allowed_prefixes: Set[str], exclude_ips: Set[str]) -> List[str]:
    """Read OS ARP cache to prioritize already-known LAN devices (e.g., phone on Wi-Fi)."""
    neighbors: List[str] = []
    seen: Set[str] = set()
    try:
        proc = subprocess.run(
            ["arp", "-a"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if proc.returncode != 0:
            return neighbors
        for match in _IPV4_RE.findall(proc.stdout):
            if match in exclude_ips or match in seen:
                continue
            if not _is_usable_lan_ipv4(match):
                continue
            prefix = ".".join(match.split(".")[:3])
            if allowed_prefixes and prefix not in allowed_prefixes:
                continue
            last_octet = int(match.split(".")[3])
            if last_octet in (0, 255):
                continue
            seen.add(match)
            neighbors.append(match)
    except Exception:
        pass
    return neighbors


def _tcp_port_open(ip: str, port: int, timeout: float) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        return sock.connect_ex((ip, port)) == 0
    except OSError:
        return False
    finally:
        sock.close()


def verify_ip_webcam_host(
    ip: str,
    port: int = DEFAULT_IP_WEBCAM_PORT,
    timeout: float = 0.85,
) -> Optional[str]:
    """Confirm `ip:port` serves an Android IP Webcam MJPEG stream and return its URL."""
    # Check standard MJPEG video paths first using header-only read (non-blocking)
    for path in ("/video", "/videofeed"):
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn = http.client.HTTPConnection(ip, port, timeout=timeout)
            conn.request("GET", path, headers={"User-Agent": "FitnessTrainerCV/2.0"})
            resp = conn.getresponse()
            ctype = (resp.getheader("Content-Type") or "").lower()
            if resp.status == 200 and (
                "multipart/x-mixed-replace" in ctype or "image/jpeg" in ctype
            ):
                return f"http://{ip}:{port}{path}"
        except Exception:
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    # Fallback probe: Android IP Webcam status.json endpoint
    conn = None
    try:
        conn = http.client.HTTPConnection(ip, port, timeout=timeout)
        conn.request("GET", "/status.json", headers={"User-Agent": "FitnessTrainerCV/2.0"})
        resp = conn.getresponse()
        if resp.status == 200:
            raw = resp.read(4096)
            payload = json.loads(raw.decode("utf-8", errors="ignore"))
            if isinstance(payload, dict) and (
                "curvals" in payload or "video_connections" in payload
            ):
                return f"http://{ip}:{port}/video"
    except Exception:
        pass
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    return None


def _probe_candidate_batch(
    ips: List[str],
    port: int,
    tcp_timeout: float,
    http_timeout: float,
    stop_event: Optional[threading.Event] = None,
    max_workers: int = 64,
) -> Optional[str]:
    if not ips:
        return None
    if stop_event is not None and stop_event.is_set():
        return None

    open_hosts: List[str] = []

    def _check_tcp(host: str) -> Optional[str]:
        if stop_event is not None and stop_event.is_set():
            return None
        return host if _tcp_port_open(host, port, tcp_timeout) else None

    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(ips)))) as pool:
        futures = [pool.submit(_check_tcp, ip) for ip in ips]
        for fut in as_completed(futures):
            if stop_event is not None and stop_event.is_set():
                break
            try:
                hit = fut.result()
                if hit:
                    open_hosts.append(hit)
            except Exception:
                continue

    for host in open_hosts:
        if stop_event is not None and stop_event.is_set():
            return None
        url = verify_ip_webcam_host(host, port=port, timeout=http_timeout)
        if url is not None:
            return url
    return None


def discover_ip_webcam(
    port: int = DEFAULT_IP_WEBCAM_PORT,
    tcp_timeout: float = 0.22,
    http_timeout: float = 0.85,
    stop_event: Optional[threading.Event] = None,
) -> Optional[str]:
    """Auto-discover an Android IP Webcam running on port 8080 on the local Wi-Fi subnet.

    Strategy:
    1. Identify local private IPv4 subnets (primary Wi-Fi/LAN subnet first).
    2. Probe ARP cache neighbors first (~50-150ms when phone is already on LAN).
    3. If not found in ARP cache, scan the remaining hosts of the primary `/24` subnet
       (and up to 1 additional local `/24` subnet) concurrently.
    """
    local_ips = get_local_lan_ips()
    if not local_ips:
        logger.debug("No local private IPv4 interface found for IP Webcam auto-discovery.")
        return None

    local_set = set(local_ips)
    # Limit full /24 scan to the primary 2 local subnets to stay fast on VPN/Docker hosts
    prefixes: List[str] = []
    for ip in local_ips:
        prefix = ".".join(ip.split(".")[:3])
        if prefix not in prefixes:
            prefixes.append(prefix)
    prefixes = prefixes[:2]
    prefix_set = set(prefixes)

    # Phase 1: Fast ARP neighbor check
    arp_hosts = get_arp_neighbors(prefix_set, exclude_ips=local_set)
    if arp_hosts:
        hit = _probe_candidate_batch(
            arp_hosts,
            port=port,
            tcp_timeout=min(tcp_timeout + 0.05, 0.35),
            http_timeout=http_timeout,
            stop_event=stop_event,
            max_workers=32,
        )
        if hit is not None:
            logger.info("Auto-discovered Android IP Webcam via ARP fast-probe: %s", hit)
            return hit

    # Phase 2: Concurrent /24 subnet scan excluding already-probed hosts
    probed = set(arp_hosts) | local_set
    remaining: List[str] = []
    for prefix in prefixes:
        for octet in range(1, 255):
            candidate = f"{prefix}.{octet}"
            if candidate not in probed:
                remaining.append(candidate)

    hit = _probe_candidate_batch(
        remaining,
        port=port,
        tcp_timeout=tcp_timeout,
        http_timeout=http_timeout,
        stop_event=stop_event,
        max_workers=64,
    )
    if hit is not None:
        logger.info("Auto-discovered Android IP Webcam on local subnet: %s", hit)
    return hit


class MJPEGStreamReader:
    """Zero-lag, timeout-safe HTTP MJPEG reader for Android IP Webcam.

    Runs a lightweight background socket-drain thread that continuously consumes the TCP
    buffer and retains ONLY the single newest raw JPEG payload (never decoding stale
    intermediate frames). This eliminates multi-second Wi-Fi buffer lag so the phone feed
    stays tightly synchronized with the laptop webcam.
    """

    def __init__(self, url: str, timeout: float = 5.0, max_width: int = 640) -> None:
        self.url = url
        self.timeout = timeout
        self.max_width = max_width
        self._conn: Optional[http.client.HTTPConnection] = None
        self._resp: Optional[http.client.HTTPResponse] = None
        self._boundary: Optional[bytes] = None
        self._buffer = bytearray()
        self._opened = False

        # Background zero-lag socket-drain state
        self._cond = threading.Condition()
        self._stop_drain = threading.Event()
        self._drain_thread: Optional[threading.Thread] = None
        self._latest_jpeg: Optional[bytes] = None
        self._latest_seq: int = 0
        self._consumed_seq: int = 0

    @property
    def is_opened(self) -> bool:
        return self._opened and self._resp is not None

    @staticmethod
    def _extract_boundary(content_type: str) -> Optional[bytes]:
        for part in content_type.split(";"):
            part = part.strip()
            if part.lower().startswith("boundary="):
                val = part.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    if not val.startswith("--"):
                        val = "--" + val
                    return val.encode("ascii", errors="ignore")
        return None

    def open(self) -> bool:
        """Open the HTTP MJPEG stream and start the zero-lag socket-drain thread."""
        self.close()
        parsed = urlparse(self.url)
        host = parsed.hostname
        if not host:
            return False
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        path = parsed.path or "/video"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        try:
            if parsed.scheme == "https":
                self._conn = http.client.HTTPSConnection(host, port, timeout=self.timeout)
            else:
                self._conn = http.client.HTTPConnection(host, port, timeout=self.timeout)
            self._conn.request(
                "GET",
                path,
                headers={
                    "User-Agent": "FitnessTrainerCV/2.0",
                    "Connection": "keep-alive",
                },
            )
            resp = self._conn.getresponse()
            if resp.status != 200:
                self.close()
                return False
            ctype_raw = resp.getheader("Content-Type") or ""
            ctype = ctype_raw.lower()
            if "multipart" not in ctype and "jpeg" not in ctype and "octet-stream" not in ctype:
                self.close()
                return False
            self._boundary = self._extract_boundary(ctype_raw)
            self._resp = resp
            self._buffer.clear()
            self._latest_jpeg = None
            self._latest_seq = 0
            self._consumed_seq = 0
            self._stop_drain.clear()
            self._opened = True

            self._drain_thread = threading.Thread(
                target=self._drain_loop,
                name="mjpeg-socket-drain",
                daemon=True,
            )
            self._drain_thread.start()
            return True
        except Exception as exc:
            logger.debug("MJPEGStreamReader failed to open %s: %s", self.url, exc)
            self.close()
            return False

    def _extract_complete_jpegs(self) -> List[bytes]:
        """Extract all complete JPEG payloads currently buffered (immune to EXIF markers)."""
        frames: List[bytes] = []

        # Method 1: Structured HTTP multipart parsing (Content-Length or boundary-delimited)
        while True:
            hdr_end = self._buffer.find(b"\r\n\r\n")
            if hdr_end == -1:
                break

            header_block = bytes(self._buffer[:hdr_end])
            # Check if header_block actually looks like a multipart header (not raw JPEG)
            if b"\xff\xd8" in header_block[:8]:
                break

            content_length: Optional[int] = None
            for line in header_block.split(b"\r\n"):
                low_line = line.lower()
                if low_line.startswith(b"content-length:"):
                    try:
                        content_length = int(line.split(b":", 1)[1].strip())
                    except ValueError:
                        content_length = None
                    break

            body_start = hdr_end + 4

            if content_length is not None and 100 < content_length < 4_000_000:
                body_end = body_start + content_length
                if len(self._buffer) < body_end:
                    # Wait for the remaining bytes of this frame
                    break
                payload = bytes(self._buffer[body_start:body_end])
                del self._buffer[:body_end]
                if payload.startswith(b"\xff\xd8"):
                    frames.append(payload)
                continue

            # Boundary-delimited fallback when Content-Length header is omitted
            if self._boundary is not None:
                next_b = self._buffer.find(self._boundary, body_start)
                if next_b == -1:
                    break
                payload = bytes(self._buffer[body_start:next_b]).rstrip(b"\r\n")
                del self._buffer[:next_b]
                soi = payload.find(b"\xff\xd8")
                eoi = payload.rfind(b"\xff\xd9")
                if soi != -1 and eoi > soi:
                    frames.append(payload[soi : eoi + 2])
                continue

            # No Content-Length and no known boundary: fall through to raw SOI/EOI scan
            break

        if frames:
            return frames

        # Method 2: Raw SOI/EOI fallback (first SOI to last EOI for single-frame streams)
        if self._boundary is None:
            soi = self._buffer.find(b"\xff\xd8")
            if soi != -1:
                eoi = self._buffer.rfind(b"\xff\xd9")
                if eoi > soi:
                    payload = bytes(self._buffer[soi : eoi + 2])
                    del self._buffer[: eoi + 2]
                    frames.append(payload)

        return frames

    def _read_chunk(self) -> bytes:
        resp = self._resp
        if resp is None:
            return b""
        # `read1` returns immediately with whatever packet arrived over Wi-Fi (no full-buffer stall)
        if hasattr(resp, "read1"):
            return resp.read1(32768)
        return resp.read(8192)

    def _drain_loop(self) -> None:
        """Continuously drain TCP socket so only the freshest live JPEG frame is ever held."""
        max_buffer_bytes = 4_500_000
        try:
            while self._opened and not self._stop_drain.is_set():
                chunk = self._read_chunk()
                if not chunk:
                    break
                self._buffer.extend(chunk)

                jpegs = self._extract_complete_jpegs()
                if jpegs:
                    newest = jpegs[-1]
                    with self._cond:
                        self._latest_jpeg = newest
                        self._latest_seq += 1
                        self._cond.notify_all()

                if len(self._buffer) > max_buffer_bytes:
                    cut = -1
                    if self._boundary is not None:
                        cut = self._buffer.rfind(self._boundary)
                    if cut <= 0:
                        cut = self._buffer.rfind(b"\xff\xd8")
                    if cut > 0:
                        del self._buffer[:cut]
                    else:
                        self._buffer.clear()
        except Exception as exc:
            logger.debug("MJPEGStreamReader drain ended on %s: %s", self.url, exc)
        finally:
            with self._cond:
                self._opened = False
                self._cond.notify_all()

    def _decode_and_resize(self, jpg_bytes: bytes) -> Optional[np.ndarray]:
        arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
        # Fast 1/2 IDCT hardware-accelerated libjpeg decode only for huge 1080p+ frames (>150 KB)
        flag = cv2.IMREAD_REDUCED_COLOR_2 if len(jpg_bytes) > 150_000 else cv2.IMREAD_COLOR
        frame = cv2.imdecode(arr, flag)
        if frame is None or frame.size == 0:
            if flag != cv2.IMREAD_COLOR:
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                return None
        return self._resize_if_needed(frame)

    def read(self, wait_timeout: float = 3.5) -> Tuple[bool, Optional[np.ndarray]]:
        """Decode and return the freshest live frame from the background drain buffer."""
        with self._cond:
            if not self._opened and self._latest_seq <= self._consumed_seq:
                return False, None
            if self._latest_seq <= self._consumed_seq:
                self._cond.wait(timeout=wait_timeout)
            if self._latest_seq <= self._consumed_seq or self._latest_jpeg is None:
                return False, None
            jpg_bytes = self._latest_jpeg
            self._consumed_seq = self._latest_seq

        frame = self._decode_and_resize(jpg_bytes)
        if frame is None:
            return False, None
        return True, frame

    def _resize_if_needed(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        max_dim = max(h, w)
        if max_dim > self.max_width and max_dim > 0:
            scale = self.max_width / float(max_dim)
            new_w = max(2, int(round(w * scale)))
            new_h = max(2, int(round(h * scale)))
            return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return frame

    def close(self) -> None:
        """Stop background drain thread and close the HTTP socket cleanly."""
        self._stop_drain.set()
        with self._cond:
            self._opened = False
            self._cond.notify_all()

        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
            self._resp = None
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

        if self._drain_thread is not None and self._drain_thread is not threading.current_thread():
            self._drain_thread.join(timeout=1.0)
        self._drain_thread = None
        self._boundary = None
        self._buffer.clear()
