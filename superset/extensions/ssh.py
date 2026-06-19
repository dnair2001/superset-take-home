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
import os
import subprocess
import tempfile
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
    from cryptography.hazmat.primitives.asymmetric.types import PublicKeyTypes

    from superset.databases.ssh_tunnel.models import SSHTunnel

logger = logging.getLogger(__name__)


def _parse_authorized_key(authorized_key: str) -> "PublicKeyTypes":
    """
    Parse a host key in authorized-key form (``"<type> <base64>[ comment]"``) into a
    cryptography public key object. The optional trailing comment field and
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
        base64.b64decode(key_b64, validate=True)
    except (binascii.Error, ValueError) as ex:
        raise ValueError("Host key base64 payload could not be decoded") from ex
    ssh_key_data = f"{key_type} {key_b64}".encode()
    try:
        return load_ssh_public_key(ssh_key_data)
    except (ValueError, UnsupportedAlgorithm) as ex:
        raise ValueError(f"Host key could not be parsed: {ex}") from ex


def _serialize_public_key(key: "PublicKeyTypes") -> bytes:
    """Serialize a cryptography public key to OpenSSH wire format for comparison."""
    return key.public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH)


def _scan_remote_host_keys(
    host: str, port: int, timeout: float
) -> subprocess.CompletedProcess[str]:
    """Run ``ssh-keyscan`` and return the completed process.

    :raises SSHTunnelHostKeyVerificationError: on any failure to run the scan.
    """
    cmd = [  # noqa: S607
        "ssh-keyscan",
        "-p",
        str(port),
        "-T",
        str(max(1, int(timeout))),
        host,
    ]
    try:
        return subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout + 5,
        )
    except FileNotFoundError as ex:
        raise SSHTunnelHostKeyVerificationError(
            message=(
                "ssh-keyscan is required for host key verification "
                "but was not found on this system"
            )
        ) from ex
    except (subprocess.TimeoutExpired, OSError) as ex:
        raise SSHTunnelHostKeyVerificationError(
            message=f"Could not connect to the SSH server: {ex}"
        ) from ex


def _keyscan_matches_expected(keyscan_stdout: str, expected_pub_bytes: bytes) -> bool:
    """Return ``True`` if any key in the ssh-keyscan output matches *expected*."""
    for line in keyscan_stdout.strip().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        key_data = f"{parts[1]} {parts[2]}".encode()
        try:
            remote_key = load_ssh_public_key(key_data)
        except (ValueError, UnsupportedAlgorithm):
            continue
        if _serialize_public_key(remote_key) == expected_pub_bytes:
            return True
    return False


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

    def _verify_host_key(self, ssh_tunnel: "SSHTunnel") -> "PublicKeyTypes | None":
        """
        Opt-in defense-in-depth: verify the SSH server's host key before opening the
        tunnel, to resist man-in-the-middle attacks.

        Uses ``ssh-keyscan`` to retrieve the remote server's host keys and compares
        them against the expected key using the ``cryptography`` library.

        :returns: the parsed expected host key when one is configured, or ``None``
            when no key is configured.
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

        result = _scan_remote_host_keys(
            ssh_tunnel.server_address,
            ssh_tunnel.server_port,
            sshtunnel.SSH_TIMEOUT,
        )

        if _keyscan_matches_expected(
            result.stdout, _serialize_public_key(expected_key)
        ):
            return expected_key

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
            params["ssh_pkey"] = ssh_tunnel.private_key

        temp_key_path: str | None = None
        try:
            if ssh_tunnel.private_key:
                fd, temp_key_path = tempfile.mkstemp(suffix=".pem")
                with os.fdopen(fd, "w") as f:
                    f.write(ssh_tunnel.private_key)
                os.chmod(temp_key_path, 0o600)
                params["ssh_pkey"] = temp_key_path
                if ssh_tunnel.private_key_password:
                    params["ssh_private_key_password"] = ssh_tunnel.private_key_password

            return sshtunnel.open_tunnel(**params)
        finally:
            if temp_key_path and os.path.exists(temp_key_path):
                os.unlink(temp_key_path)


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
