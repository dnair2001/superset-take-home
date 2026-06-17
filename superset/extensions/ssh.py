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

import asyncio
import logging
import threading
from typing import Any, TYPE_CHECKING

import asyncssh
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

_KnownHosts = tuple[
    list[asyncssh.SSHKey],
    list[asyncssh.SSHKey],
    list[asyncssh.SSHKey],
]


def _parse_authorized_key(authorized_key: str) -> asyncssh.SSHKey:
    """
    Parse a host key in authorized-key form (``"<type> <base64>[ comment]"``) into an
    :class:`asyncssh.SSHKey`. The optional trailing comment field and surrounding
    whitespace are ignored.

    :raises ValueError: if the value is empty or cannot be parsed as a host key.
    """
    fields = authorized_key.strip().split()
    if len(fields) < 2:
        raise ValueError("Host key must be in 'ssh-<type> <base64>' form")
    key_line = f"{fields[0]} {fields[1]}"
    try:
        return asyncssh.import_public_key(key_line)
    except (asyncssh.KeyImportError, asyncssh.KeyEncryptionError, ValueError) as ex:
        raise ValueError(f"Host key could not be parsed: {ex}") from ex


class _SSHTunnelContextManager:
    """Synchronous SSH tunnel context manager backed by asyncssh.

    Runs an asyncio event loop on a background daemon thread and manages the
    asyncssh connection + local port-forward listener.  The public interface
    mirrors :class:`sshtunnel.SSHTunnelForwarder` closely enough that callers
    that only read ``local_bind_address`` / ``local_bind_port`` keep working.
    """

    def __init__(
        self,
        conn_kwargs: dict[str, Any],
        local_bind_host: str,
        remote_host: str,
        remote_port: int,
        tunnel_timeout: float,
        ssh_timeout: float,
    ) -> None:
        self._conn_kwargs = conn_kwargs
        self._local_bind_host = local_bind_host
        self._remote_host = remote_host
        self._remote_port = remote_port
        self.tunnel_timeout = tunnel_timeout
        self.ssh_timeout = ssh_timeout

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._conn: asyncssh.SSHClientConnection | None = None
        self._listener: asyncssh.SSHListener | None = None
        self._local_port: int = 0

    @property
    def local_bind_address(self) -> tuple[str, int]:
        return (self._local_bind_host, self._local_port)

    @property
    def local_bind_port(self) -> int:
        return self._local_port

    async def _start(self) -> None:
        conn = await asyncio.wait_for(
            asyncssh.connect(**self._conn_kwargs),
            timeout=self.ssh_timeout,
        )
        self._conn = conn
        listener = await conn.forward_local_port(
            self._local_bind_host,
            0,
            self._remote_host,
            self._remote_port,
        )
        self._listener = listener
        self._local_port = listener.get_port()

    async def _stop(self) -> None:
        if self._listener:
            self._listener.close()
            self._listener = None
        if self._conn:
            self._conn.close()
            await self._conn.wait_closed()
            self._conn = None

    def __enter__(self) -> "_SSHTunnelContextManager":
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        try:
            future = asyncio.run_coroutine_threadsafe(self._start(), self._loop)
            future.result(timeout=self.tunnel_timeout)
        except asyncssh.HostKeyNotVerifiable as ex:
            self._cleanup()
            raise SSHTunnelHostKeyVerificationError(
                message=(
                    "The SSH server presented a host key that does not match the "
                    "expected server host key configured for this tunnel."
                )
            ) from ex
        except asyncssh.PermissionDenied as ex:
            self._cleanup()
            raise SSHTunnelHostKeyVerificationError(
                message=f"SSH authentication failed: {ex}"
            ) from ex
        except (OSError, asyncio.TimeoutError, asyncssh.Error) as ex:
            self._cleanup()
            raise SSHTunnelHostKeyVerificationError(
                message=f"Could not establish SSH tunnel: {ex}"
            ) from ex
        return self

    def __exit__(self, *args: object) -> None:
        if self._loop and self._loop.is_running():
            future = asyncio.run_coroutine_threadsafe(self._stop(), self._loop)
            try:
                future.result(timeout=5.0)
            except Exception:  # noqa: BLE001
                logger.warning("Error while closing SSH tunnel", exc_info=True)
        self._cleanup()

    def _cleanup(self) -> None:
        if self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._loop and not self._loop.is_closed():
            self._loop.close()
            self._loop = None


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
        self,
        sqlalchemy_url: str,
        server: _SSHTunnelContextManager,
    ) -> str:
        # override any ssh tunnel configuration object
        url = make_url_safe(sqlalchemy_url)
        return url.set(
            host=server.local_bind_address[0],
            port=server.local_bind_port,
        )

    def _get_known_hosts(
        self,
        ssh_tunnel: "SSHTunnel",
    ) -> _KnownHosts | None:
        """
        Build the ``known_hosts`` argument for :func:`asyncssh.connect`.

        Behavior mirrors the former ``_verify_host_key`` probe:

        - If the tunnel declares an expected ``server_host_key``, parse it and
          return a ``(host_keys, host_certs, ca_keys)`` tuple so asyncssh
          verifies the server's identity during the handshake.
        - If no expected key is set and ``SSH_TUNNEL_STRICT_HOST_KEY_CHECKING``
          is enabled, fail closed.
        - Otherwise return ``None`` (no host-key checking), preserving the
          pre-existing unverified behavior.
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

        return ([expected_key], [], [])

    def create_tunnel(
        self,
        ssh_tunnel: "SSHTunnel",
        sqlalchemy_database_uri: str,
    ) -> _SSHTunnelContextManager:
        from superset.utils.ssh_tunnel import get_default_port

        url = make_url_safe(sqlalchemy_database_uri)
        backend = url.get_backend_name()
        port = url.port or get_default_port(backend)
        if not port:
            raise SSHTunnelDatabasePortError()

        known_hosts = self._get_known_hosts(ssh_tunnel)

        conn_kwargs: dict[str, Any] = {
            "host": ssh_tunnel.server_address,
            "port": ssh_tunnel.server_port,
            "username": ssh_tunnel.username,
            "known_hosts": known_hosts,
        }

        if ssh_tunnel.password:
            conn_kwargs["password"] = ssh_tunnel.password
        elif ssh_tunnel.private_key:
            private_key = asyncssh.import_private_key(
                ssh_tunnel.private_key,
                ssh_tunnel.private_key_password,
            )
            conn_kwargs["client_keys"] = [private_key]

        return _SSHTunnelContextManager(
            conn_kwargs=conn_kwargs,
            local_bind_host=self.local_bind_address,
            remote_host=url.host,
            remote_port=port,
            tunnel_timeout=self.tunnel_timeout,
            ssh_timeout=self.ssh_timeout,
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
