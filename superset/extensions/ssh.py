# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

from __future__ import annotations

import base64
import logging
import os
import socket
import subprocess
import tempfile
import time
from typing import TYPE_CHECKING

from cryptography.hazmat.primitives.serialization import (
    Encoding,
    load_pem_private_key,
    load_ssh_private_key,
    NoEncryption,
    PrivateFormat,
)
from flask import Flask

from superset.commands.database.ssh_tunnel.exceptions import (
    SSHTunnelDatabasePortError,
    SSHTunnelHostKeyVerificationError,
)
from superset.databases.utils import make_url_safe
from superset.utils.class_utils import load_class_from_name

if TYPE_CHECKING:
    from superset.databases.ssh_tunnel.models import SSHTunnel

logger = logging.getLogger(__name__)

# Defaults matching the previous sshtunnel-based implementation.
TUNNEL_TIMEOUT: float = 10.0
SSH_TIMEOUT: float = 10.0


def _parse_authorized_key(authorized_key: str) -> tuple[str, bytes]:
    """
    Parse a host key in authorized-key form (``"<type> <base64>[ comment]"``) into a
    tuple of (key_type, raw_key_bytes). The optional trailing comment field and
    surrounding whitespace are ignored.

    :raises ValueError: if the value is empty or cannot be parsed as a host key.
    """
    fields = authorized_key.strip().split()
    if len(fields) < 2:
        raise ValueError("Host key must be in 'ssh-<type> <base64>' form")
    key_type, key_b64 = fields[0], fields[1]
    try:
        key_bytes = base64.b64decode(key_b64, validate=True)
    except Exception as ex:
        raise ValueError("Host key base64 payload could not be decoded") from ex
    return key_type, key_bytes


def _get_free_port() -> int:
    """Find a free TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class SubprocessSSHTunnel:
    """
    A context-manager-based SSH tunnel implementation using the system ``ssh`` binary.
    Provides the same interface expected by :meth:`SSHManager.build_sqla_url`.
    """

    def __init__(
        self,
        ssh_address: tuple[str, int],
        ssh_username: str,
        remote_bind_address: tuple[str, int],
        local_bind_address: str,
        ssh_password: str | None = None,
        ssh_private_key: str | None = None,
        ssh_private_key_password: str | None = None,
        expected_host_key: str | None = None,
        ssh_timeout: float = 10.0,
    ) -> None:
        self._ssh_host, self._ssh_port = ssh_address
        self._ssh_username = ssh_username
        self._remote_host, self._remote_port = remote_bind_address
        self._local_bind_addr = local_bind_address
        self._ssh_password = ssh_password
        self._ssh_private_key = ssh_private_key
        self._ssh_private_key_password = ssh_private_key_password
        self._expected_host_key = expected_host_key
        self._ssh_timeout = ssh_timeout

        self._local_port: int | None = None
        self._process: subprocess.Popen | None = None  # type: ignore[type-arg]
        self._temp_files: list[str] = []

    @property
    def local_bind_address(self) -> tuple[str, int]:
        return (self._local_bind_addr, self._local_port or 0)

    @property
    def local_bind_port(self) -> int:
        return self._local_port or 0

    def _write_temp_file(self, content: str, mode: int = 0o600) -> str:
        """Write content to a secure temporary file and return its path."""
        fd, path = tempfile.mkstemp()
        try:
            os.write(fd, content.encode())
        finally:
            os.close(fd)
        os.chmod(path, mode)
        self._temp_files.append(path)
        return path

    def _build_ssh_command(self, key_file: str | None) -> list[str]:
        """Build the ssh command arguments for the tunnel."""
        local_port = self._local_port
        cmd = [
            "ssh",
            "-N",  # No remote command
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            f"ConnectTimeout={int(self._ssh_timeout)}",
            "-o",
            "BatchMode=yes",
            "-p",
            str(self._ssh_port),
            "-L",
            f"{self._local_bind_addr}:{local_port}:{self._remote_host}:{self._remote_port}",
        ]

        if key_file:
            cmd.extend(["-i", key_file])

        if self._expected_host_key:
            # Write expected host key to a temporary known_hosts file
            known_hosts_entry = (
                f"[{self._ssh_host}]:{self._ssh_port} {self._expected_host_key}"
            )
            known_hosts_file = self._write_temp_file(known_hosts_entry)
            cmd.extend(
                [
                    "-o",
                    f"UserKnownHostsFile={known_hosts_file}",
                    "-o",
                    "StrictHostKeyChecking=yes",
                ]
            )
        else:
            cmd.extend(
                [
                    "-o",
                    "StrictHostKeyChecking=no",
                    "-o",
                    "UserKnownHostsFile=/dev/null",
                ]
            )

        cmd.append(f"{self._ssh_username}@{self._ssh_host}")
        return cmd

    def _prepare_key_file(self) -> str | None:
        """Write the private key to a temporary file in OpenSSH format."""
        if not self._ssh_private_key:
            return None

        key_bytes = self._ssh_private_key.encode()
        password = (
            self._ssh_private_key_password.encode()
            if self._ssh_private_key_password
            else None
        )

        # Try loading as PEM first, then as OpenSSH format
        try:
            private_key = load_pem_private_key(key_bytes, password=password)
        except (ValueError, TypeError):
            private_key = load_ssh_private_key(key_bytes, password=password)

        # Serialize to PEM format (unencrypted) for the ssh command
        pem_bytes = private_key.private_bytes(
            encoding=Encoding.PEM,
            format=PrivateFormat.OpenSSH,
            encryption_algorithm=NoEncryption(),
        )

        return self._write_temp_file(pem_bytes.decode())

    def __enter__(self) -> "SubprocessSSHTunnel":
        self._local_port = _get_free_port()
        key_file = self._prepare_key_file()
        cmd = self._build_ssh_command(key_file)

        self._process = subprocess.Popen(  # noqa: S603
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        # Wait for the tunnel to be ready by polling the local port
        deadline = time.monotonic() + self._ssh_timeout
        while time.monotonic() < deadline:
            # Check if process exited (indicates failure)
            if self._process.poll() is not None:
                stderr = (
                    self._process.stderr.read().decode() if self._process.stderr else ""
                )
                raise SSHTunnelHostKeyVerificationError(
                    message=f"SSH tunnel process exited unexpectedly: {stderr.strip()}"
                )
            try:
                with socket.create_connection(
                    (self._local_bind_addr, self._local_port), timeout=0.5
                ):
                    return self
            except (ConnectionRefusedError, OSError):
                time.sleep(0.2)

        # Timeout: clean up and raise
        self._cleanup()
        raise SSHTunnelDatabasePortError()

    def __exit__(self, *args: object) -> None:
        self._cleanup()

    def _cleanup(self) -> None:
        """Terminate the SSH process and remove temporary files."""
        if self._process:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
            self._process = None
        for path in self._temp_files:
            try:
                os.unlink(path)
            except OSError:
                pass
        self._temp_files.clear()


class SSHManager:
    def __init__(self, app: Flask) -> None:
        super().__init__()
        self.local_bind_address = app.config["SSH_TUNNEL_LOCAL_BIND_ADDRESS"]
        self.strict_host_key_checking = app.config.get(
            "SSH_TUNNEL_STRICT_HOST_KEY_CHECKING", False
        )
        global TUNNEL_TIMEOUT, SSH_TIMEOUT  # noqa: PLW0603
        TUNNEL_TIMEOUT = app.config["SSH_TUNNEL_TIMEOUT_SEC"]
        SSH_TIMEOUT = app.config["SSH_TUNNEL_PACKET_TIMEOUT_SEC"]

    def build_sqla_url(self, sqlalchemy_url: str, server: SubprocessSSHTunnel) -> str:
        # override any ssh tunnel configuration object
        url = make_url_safe(sqlalchemy_url)
        return url.set(
            host=server.local_bind_address[0],
            port=server.local_bind_port,
        )

    def _scan_host_key(
        self, ssh_tunnel: "SSHTunnel"
    ) -> subprocess.CompletedProcess[str]:
        """Run ssh-keyscan against the SSH server and return the result."""
        try:
            result = subprocess.run(  # noqa: S603
                [  # noqa: S607
                    "ssh-keyscan",
                    "-p",
                    str(ssh_tunnel.server_port),
                    "-T",
                    str(int(SSH_TIMEOUT)),
                    ssh_tunnel.server_address,
                ],
                capture_output=True,
                text=True,
                timeout=SSH_TIMEOUT + 5,
            )
        except (subprocess.TimeoutExpired, OSError) as ex:
            raise SSHTunnelHostKeyVerificationError(
                message=f"Could not connect to the SSH server: {ex}"
            ) from ex

        if result.returncode != 0 or not result.stdout.strip():
            raise SSHTunnelHostKeyVerificationError(
                message=(
                    "Could not retrieve the SSH server host key: "
                    f"{result.stderr.strip()}"
                )
            )
        return result

    @staticmethod
    def _host_key_matches(
        keyscan_output: str, expected_type: str, expected_bytes: bytes
    ) -> bool:
        """Check if any key in ssh-keyscan output matches the expected key."""
        for line in keyscan_output.strip().splitlines():
            if line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 3:
                remote_type = parts[1]
                try:
                    remote_bytes = base64.b64decode(parts[2], validate=True)
                except Exception:  # noqa: BLE001, S112
                    continue
                if remote_type == expected_type and remote_bytes == expected_bytes:
                    return True
        return False

    def _verify_host_key(self, ssh_tunnel: "SSHTunnel") -> str | None:
        """
        Opt-in defense-in-depth: verify the SSH server's host key before opening the
        tunnel, to resist man-in-the-middle attacks.

        Behavior:

        - If the tunnel declares an expected ``server_host_key``, connect to the SSH
          server using ``ssh-keyscan``, read the host key it presents, and compare.
          On mismatch (or if the expected key cannot be parsed) raise
          :class:`SSHTunnelHostKeyVerificationError`.
        - If no expected key is set and ``SSH_TUNNEL_STRICT_HOST_KEY_CHECKING`` is
          enabled, fail closed and raise.
        - If no expected key is set and strict checking is disabled, do nothing,
          preserving existing (unverified) behavior.

        :returns: the raw expected host key string when one is configured (so the
            caller can pin it on the tunnel's own connection), or ``None`` when no
            key is configured.
        """
        expected_raw = ssh_tunnel.server_host_key

        if not expected_raw or not expected_raw.strip():
            if self.strict_host_key_checking:
                raise SSHTunnelHostKeyVerificationError(
                    message=(
                        "SSH_TUNNEL_STRICT_HOST_KEY_CHECKING is enabled but no "
                        "expected server host key is configured for this tunnel."
                    )
                )
            return None

        try:
            _parse_authorized_key(expected_raw)
        except ValueError as ex:
            raise SSHTunnelHostKeyVerificationError(
                message=f"The configured expected server host key is invalid: {ex}"
            ) from ex

        result = self._scan_host_key(ssh_tunnel)
        expected_type, expected_bytes = _parse_authorized_key(expected_raw)

        if not self._host_key_matches(result.stdout, expected_type, expected_bytes):
            logger.warning(
                "SSH host key mismatch for %s:%s",
                ssh_tunnel.server_address,
                ssh_tunnel.server_port,
            )
            raise SSHTunnelHostKeyVerificationError(
                message=(
                    "The SSH server presented a host key that does not match the "
                    "expected server host key configured for this tunnel."
                )
            )

        return expected_raw.strip()

    def create_tunnel(
        self,
        ssh_tunnel: "SSHTunnel",
        sqlalchemy_database_uri: str,
    ) -> SubprocessSSHTunnel:
        from superset.utils.ssh_tunnel import get_default_port

        url = make_url_safe(sqlalchemy_database_uri)
        backend = url.get_backend_name()
        port = url.port or get_default_port(backend)
        if not port:
            raise SSHTunnelDatabasePortError()

        # Opt-in host-key verification runs before the tunnel is opened.
        expected_host_key = self._verify_host_key(ssh_tunnel)

        return SubprocessSSHTunnel(
            ssh_address=(ssh_tunnel.server_address, ssh_tunnel.server_port),
            ssh_username=ssh_tunnel.username,
            remote_bind_address=(url.host, port),
            local_bind_address=self.local_bind_address,
            ssh_password=ssh_tunnel.password,
            ssh_private_key=ssh_tunnel.private_key,
            ssh_private_key_password=ssh_tunnel.private_key_password,
            expected_host_key=expected_host_key,
            ssh_timeout=SSH_TIMEOUT,
        )


class SSHManagerFactory:
    def __init__(self) -> None:
        self._ssh_manager: SSHManager | None = None

    def init_app(self, app: Flask) -> None:
        self._ssh_manager = load_class_from_name(
            app.config["SSH_TUNNEL_MANAGER_CLASS"]
        )(app)

    @property
    def instance(self) -> SSHManager:
        return self._ssh_manager  # type: ignore
