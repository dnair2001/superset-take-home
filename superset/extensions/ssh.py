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
import shutil
import subprocess
from io import StringIO
from typing import TYPE_CHECKING

import sshtunnel
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    load_ssh_public_key,
    PublicFormat,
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

_SSH_KEYSCAN_BIN = shutil.which("ssh-keyscan") or "ssh-keyscan"


def _parse_authorized_key(authorized_key: str) -> bytes:
    """
    Parse a host key in authorized-key form (``"<type> <base64>[ comment]"``) and
    return its canonical OpenSSH serialization bytes for comparison.

    :raises ValueError: if the value is empty or cannot be parsed as a host key.
    """
    fields = authorized_key.strip().split()
    if len(fields) < 2:
        raise ValueError("Host key must be in 'ssh-<type> <base64>' form")
    key_type, key_b64 = fields[0], fields[1]
    try:
        # validate=True so malformed characters raise instead of being silently
        # dropped, which could otherwise pin an unintended key value.
        base64.b64decode(key_b64, validate=True)
    except (binascii.Error, ValueError) as ex:
        raise ValueError("Host key base64 payload could not be decoded") from ex
    try:
        key = load_ssh_public_key(f"{key_type} {key_b64}".encode())
    except (ValueError, UnsupportedAlgorithm) as ex:
        raise ValueError(f"Host key could not be parsed: {ex}") from ex
    return key.public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH)


def _fetch_remote_host_key(
    host: str, port: int, key_type: str, timeout: int
) -> bytes | None:
    """
    Run ``ssh-keyscan`` against *host:port* and return the canonical OpenSSH
    serialization of the first key whose type matches *key_type*, or ``None``
    if no matching key is found.
    """
    try:
        result = subprocess.run(  # noqa: S603
            [
                _SSH_KEYSCAN_BIN,
                "-p",
                str(port),
                "-T",
                str(timeout),
                "-t",
                key_type.replace("ssh-", ""),
                host,
            ],
            capture_output=True,
            text=True,
            timeout=timeout + 10,
        )
    except (subprocess.TimeoutExpired, OSError) as ex:
        raise SSHTunnelHostKeyVerificationError(
            message=f"Could not connect to the SSH server: {ex}"
        ) from ex

    for line in result.stdout.strip().split("\n"):
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split(None, 2)
        if len(parts) >= 3:
            try:
                remote_key = load_ssh_public_key(f"{parts[1]} {parts[2]}".encode())
                return remote_key.public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH)
            except (ValueError, UnsupportedAlgorithm):
                continue
    return None


class SSHManager:
    def __init__(self, app: Flask) -> None:
        super().__init__()
        self.local_bind_address = app.config["SSH_TUNNEL_LOCAL_BIND_ADDRESS"]
        self.strict_host_key_checking = app.config.get(
            "SSH_TUNNEL_STRICT_HOST_KEY_CHECKING", False
        )
        sshtunnel.TUNNEL_TIMEOUT = app.config["SSH_TUNNEL_TIMEOUT_SEC"]
        sshtunnel.SSH_TIMEOUT = app.config["SSH_TUNNEL_PACKET_TIMEOUT_SEC"]

    def build_sqla_url(
        self, sqlalchemy_url: str, server: sshtunnel.SSHTunnelForwarder
    ) -> str:
        # override any ssh tunnel configuration object
        url = make_url_safe(sqlalchemy_url)
        return url.set(
            host=server.local_bind_address[0],
            port=server.local_bind_port,
        )

    def _verify_host_key(self, ssh_tunnel: "SSHTunnel") -> bytes | None:
        """
        Opt-in defense-in-depth: verify the SSH server's host key before opening the
        tunnel, to resist man-in-the-middle attacks.

        Uses ``ssh-keyscan`` and the ``cryptography`` library instead of paramiko so
        that the codebase carries no GPL-licensed direct dependency.

        Behavior:

        - If the tunnel declares an expected ``server_host_key``, run ``ssh-keyscan``
          against the SSH server, parse both keys with ``cryptography``, and compare
          their canonical OpenSSH serializations. On mismatch (or if the expected key
          cannot be parsed) raise
          :class:`SSHTunnelHostKeyVerificationError`.
        - If no expected key is set and ``SSH_TUNNEL_STRICT_HOST_KEY_CHECKING`` is
          enabled, fail closed and raise.
        - If no expected key is set and strict checking is disabled, do nothing,
          preserving existing (unverified) behavior.

        :returns: the canonical OpenSSH serialized bytes of the expected host key when
            one is configured, or ``None`` when no key is configured.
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
            expected_bytes = _parse_authorized_key(expected_raw)
        except ValueError as ex:
            raise SSHTunnelHostKeyVerificationError(
                message=f"The configured expected server host key is invalid: {ex}"
            ) from ex

        expected_key_type = expected_raw.strip().split()[0]
        timeout = int(sshtunnel.SSH_TIMEOUT) if sshtunnel.SSH_TIMEOUT else 10

        remote_key_bytes = _fetch_remote_host_key(
            ssh_tunnel.server_address,
            ssh_tunnel.server_port,
            expected_key_type,
            timeout,
        )

        if remote_key_bytes is None:
            raise SSHTunnelHostKeyVerificationError(
                message="Could not retrieve the SSH server host key."
            )

        if remote_key_bytes != expected_bytes:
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

        return expected_bytes

    def create_tunnel(
        self,
        ssh_tunnel: "SSHTunnel",
        sqlalchemy_database_uri: str,
    ) -> sshtunnel.SSHTunnelForwarder:
        from superset.utils.ssh_tunnel import get_default_port

        url = make_url_safe(sqlalchemy_database_uri)
        backend = url.get_backend_name()
        port = url.port or get_default_port(backend)
        if not port:
            raise SSHTunnelDatabasePortError()

        # Opt-in host-key verification runs before the tunnel is opened.
        self._verify_host_key(ssh_tunnel)

        params: dict[str, object] = {
            "ssh_address_or_host": (ssh_tunnel.server_address, ssh_tunnel.server_port),
            "ssh_username": ssh_tunnel.username,
            "remote_bind_address": (url.host, port),
            "local_bind_address": (self.local_bind_address,),
            "debug_level": logging.getLogger("flask_appbuilder").level,
        }

        if ssh_tunnel.password:
            params["ssh_password"] = ssh_tunnel.password
        elif ssh_tunnel.private_key:
            private_key_file = StringIO(ssh_tunnel.private_key)
            params["ssh_pkey"] = private_key_file
            if ssh_tunnel.private_key_password:
                params["ssh_private_key_password"] = ssh_tunnel.private_key_password

        return sshtunnel.open_tunnel(**params)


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
