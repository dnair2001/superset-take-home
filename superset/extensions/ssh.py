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

import base64
import binascii
import logging
import socket
from io import StringIO
from typing import TYPE_CHECKING

from flask import Flask
from spindlex import SSHClient
from spindlex.crypto.pkey import PKey, RSAKey
from spindlex.hostkeys.policy import MissingHostKeyPolicy, WarningPolicy
from spindlex.transport import Transport

from superset.commands.database.ssh_tunnel.exceptions import (
    SSHTunnelDatabasePortError,
    SSHTunnelHostKeyVerificationError,
)
from superset.databases.utils import make_url_safe
from superset.utils.class_utils import load_class_from_name

if TYPE_CHECKING:
    from superset.databases.ssh_tunnel.models import SSHTunnel

logger = logging.getLogger(__name__)


def _find_free_port(host: str) -> int:
    """Find a free TCP port on the given host."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def _parse_authorized_key(authorized_key: str) -> PKey:
    """
    Parse a host key in authorized-key form (``"<type> <base64>[ comment]"``) into a
    :class:`spindlex.crypto.pkey.PKey`. The optional trailing comment field and
    surrounding whitespace are ignored.

    :raises ValueError: if the value is empty or cannot be parsed as a host key.
    """
    fields = authorized_key.strip().split()
    if len(fields) < 2:
        raise ValueError("Host key must be in 'ssh-<type> <base64>' form")
    key_type, key_b64 = fields[0], fields[1]
    try:
        # validate=True so malformed characters raise instead of being silently
        # dropped, which could otherwise pin an unintended key value.
        key_bytes = base64.b64decode(key_b64, validate=True)
    except (binascii.Error, ValueError) as ex:
        raise ValueError("Host key base64 payload could not be decoded") from ex
    try:
        return PKey.from_type_string(key_type, key_bytes)
    except Exception as ex:
        raise ValueError(f"Host key could not be parsed: {ex}") from ex


class _PinHostKeyPolicy(MissingHostKeyPolicy):
    """Accept only a specific expected host key; reject everything else."""

    def __init__(self, expected_key: PKey) -> None:
        self._expected_key = expected_key

    def missing_host_key(
        self, client: SSHClient, hostname: str, key: PKey
    ) -> None:
        if key != self._expected_key:
            raise SSHTunnelHostKeyVerificationError(
                message=(
                    "The SSH server presented a host key that does not match the "
                    "expected server host key configured for this tunnel."
                )
            )


class SSHTunnelForwarder:
    """Context-manager wrapper providing local port forwarding via spindlex."""

    def __init__(
        self,
        ssh_address: tuple[str, int],
        ssh_username: str,
        remote_bind_address: tuple[str, int],
        local_bind_host: str,
        ssh_password: str | None = None,
        ssh_pkey: PKey | None = None,
        ssh_host_key: PKey | None = None,
        ssh_timeout: float | None = None,
    ) -> None:
        self._ssh_address = ssh_address
        self._ssh_username = ssh_username
        self._remote_bind_address = remote_bind_address
        self._local_bind_host = local_bind_host
        self._ssh_password = ssh_password
        self._ssh_pkey = ssh_pkey
        self._ssh_host_key = ssh_host_key
        self._ssh_timeout = ssh_timeout
        self._client: SSHClient | None = None
        self._local_port: int = 0

    def __enter__(self) -> "SSHTunnelForwarder":
        port = _find_free_port(self._local_bind_host)
        client = SSHClient()

        if self._ssh_host_key is not None:
            client.set_missing_host_key_policy(_PinHostKeyPolicy(self._ssh_host_key))
        else:
            client.set_missing_host_key_policy(WarningPolicy())

        connect_kwargs: dict = {
            "hostname": self._ssh_address[0],
            "port": self._ssh_address[1],
            "username": self._ssh_username,
            "timeout": self._ssh_timeout,
        }
        if self._ssh_password:
            connect_kwargs["password"] = self._ssh_password
        if self._ssh_pkey:
            connect_kwargs["pkey"] = self._ssh_pkey

        client.connect(**connect_kwargs)
        client.create_local_port_forward(
            local_port=port,
            remote_host=self._remote_bind_address[0],
            remote_port=self._remote_bind_address[1],
        )

        self._client = client
        self._local_port = port
        return self

    def __exit__(self, *args: object) -> None:
        if self._client:
            self._client.close()
            self._client = None

    @property
    def local_bind_address(self) -> tuple[str, int]:
        return (self._local_bind_host, self._local_port)

    @property
    def local_bind_port(self) -> int:
        return self._local_port


class SSHManager:
    def __init__(self, app: Flask) -> None:
        super().__init__()
        self.local_bind_address = app.config["SSH_TUNNEL_LOCAL_BIND_ADDRESS"]
        self.strict_host_key_checking = app.config.get(
            "SSH_TUNNEL_STRICT_HOST_KEY_CHECKING", False
        )
        self.tunnel_timeout: float = app.config["SSH_TUNNEL_TIMEOUT_SEC"]
        self.ssh_timeout: float = app.config["SSH_TUNNEL_PACKET_TIMEOUT_SEC"]

    def build_sqla_url(
        self, sqlalchemy_url: str, server: SSHTunnelForwarder
    ) -> str:
        # override any ssh tunnel configuration object
        url = make_url_safe(sqlalchemy_url)
        return url.set(
            host=server.local_bind_address[0],
            port=server.local_bind_port,
        )

    def _verify_host_key(self, ssh_tunnel: "SSHTunnel") -> "PKey | None":
        """
        Opt-in defense-in-depth: verify the SSH server's host key before opening the
        tunnel, to resist man-in-the-middle attacks.

        Behavior:

        - If the tunnel declares an expected ``server_host_key``, connect to the SSH
          server, read the host key it presents, and compare. On mismatch (or if the
          expected key cannot be parsed) raise
          :class:`SSHTunnelHostKeyVerificationError`.
        - If no expected key is set and ``SSH_TUNNEL_STRICT_HOST_KEY_CHECKING`` is
          enabled, fail closed and raise.
        - If no expected key is set and strict checking is disabled, do nothing,
          preserving existing (unverified) behavior.

        :returns: the parsed expected host key when one is configured (so the caller
            can pin it on the tunnel's own connection), or ``None`` when no key is
            configured.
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
            expected_key = _parse_authorized_key(expected_raw)
        except ValueError as ex:
            raise SSHTunnelHostKeyVerificationError(
                message=f"The configured expected server host key is invalid: {ex}"
            ) from ex

        # Build the socket ourselves with an explicit timeout so the TCP connect
        # phase is bounded too.
        try:
            sock = socket.create_connection(
                (ssh_tunnel.server_address, ssh_tunnel.server_port),
                timeout=self.ssh_timeout,
            )
        except OSError as ex:
            raise SSHTunnelHostKeyVerificationError(
                message=f"Could not connect to the SSH server: {ex}"
            ) from ex

        transport = Transport(sock)
        try:
            transport.start_client(timeout=self.ssh_timeout)
            remote_key = transport.get_remote_server_key()
        except Exception as ex:  # noqa: BLE001
            raise SSHTunnelHostKeyVerificationError(
                message=f"Could not retrieve the SSH server host key: {ex}"
            ) from ex
        finally:
            transport.close()

        if remote_key != expected_key:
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

        return expected_key

    def create_tunnel(
        self,
        ssh_tunnel: "SSHTunnel",
        sqlalchemy_database_uri: str,
    ) -> SSHTunnelForwarder:
        from superset.utils.ssh_tunnel import get_default_port

        url = make_url_safe(sqlalchemy_database_uri)
        backend = url.get_backend_name()
        port = url.port or get_default_port(backend)
        if not port:
            raise SSHTunnelDatabasePortError()

        # Opt-in host-key verification runs before the tunnel is opened.
        expected_host_key = self._verify_host_key(ssh_tunnel)

        tunnel_kwargs: dict = {
            "ssh_address": (ssh_tunnel.server_address, ssh_tunnel.server_port),
            "ssh_username": ssh_tunnel.username,
            "remote_bind_address": (url.host, port),
            "local_bind_host": self.local_bind_address,
            "ssh_timeout": self.ssh_timeout,
        }

        if expected_host_key is not None:
            # Pin the expected key on the tunnel's own connection, so spindlex
            # verifies the host that actually carries traffic — closing the
            # probe-vs-tunnel TOCTOU gap.
            tunnel_kwargs["ssh_host_key"] = expected_host_key

        if ssh_tunnel.password:
            tunnel_kwargs["ssh_password"] = ssh_tunnel.password
        elif ssh_tunnel.private_key:
            private_key_file = StringIO(ssh_tunnel.private_key)
            private_key = RSAKey.from_private_key(
                private_key_file, ssh_tunnel.private_key_password
            )
            tunnel_kwargs["ssh_pkey"] = private_key

        return SSHTunnelForwarder(**tunnel_kwargs)


class SSHManagerFactory:
    def __init__(self) -> None:
        self._ssh_manager = None

    def init_app(self, app: Flask) -> None:
        self._ssh_manager = load_class_from_name(
            app.config["SSH_TUNNEL_MANAGER_CLASS"]
        )(app)

    @property
    def instance(self) -> SSHManager:
        return self._ssh_manager  # type: ignore
