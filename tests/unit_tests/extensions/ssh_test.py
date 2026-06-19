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
from unittest.mock import Mock, patch

import pytest
import sshtunnel
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from superset.commands.database.ssh_tunnel.exceptions import (
    SSHTunnelHostKeyVerificationError,
)
from superset.extensions.ssh import SSHManager, SSHManagerFactory


def _make_manager(strict: bool = False) -> SSHManager:
    """Build an ``SSHManager`` test instance with configurable strict checking."""
    app = Mock()
    app.config = {
        "SSH_TUNNEL_MAX_RETRIES": 2,
        "SSH_TUNNEL_LOCAL_BIND_ADDRESS": "127.0.0.1",
        "SSH_TUNNEL_TIMEOUT_SEC": 123.0,
        "SSH_TUNNEL_PACKET_TIMEOUT_SEC": 321.0,
        "SSH_TUNNEL_MANAGER_CLASS": "superset.extensions.ssh.SSHManager",
        "SSH_TUNNEL_STRICT_HOST_KEY_CHECKING": strict,
    }
    return SSHManager(app)


def _generate_rsa_public_key() -> rsa.RSAPublicKey:
    """Generate a random RSA public key for testing."""
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private_key.public_key()


def _authorized_key(pub_key: rsa.RSAPublicKey) -> str:
    """Render a public key in authorized-key form."""
    return pub_key.public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH).decode()


def _keyscan_output(hostname: str, pub_key: rsa.RSAPublicKey) -> str:
    """Build ``ssh-keyscan``-style output for a given key."""
    return f"{hostname} {_authorized_key(pub_key)}\n"


def _ssh_tunnel(server_host_key: str | None) -> Mock:
    """Create a mocked SSH tunnel with server connection fields populated."""
    tunnel = Mock()
    tunnel.server_address = "ssh.example.com"
    tunnel.server_port = 22
    tunnel.server_host_key = server_host_key
    return tunnel


def test_ssh_tunnel_timeout_setting() -> None:
    app = Mock()
    app.config = {
        "SSH_TUNNEL_MAX_RETRIES": 2,
        "SSH_TUNNEL_LOCAL_BIND_ADDRESS": "test",
        "SSH_TUNNEL_TIMEOUT_SEC": 123.0,
        "SSH_TUNNEL_PACKET_TIMEOUT_SEC": 321.0,
        "SSH_TUNNEL_MANAGER_CLASS": "superset.extensions.ssh.SSHManager",
    }
    factory = SSHManagerFactory()
    factory.init_app(app)
    assert sshtunnel.TUNNEL_TIMEOUT == 123.0
    assert sshtunnel.SSH_TIMEOUT == 321.0


@patch("superset.extensions.ssh.subprocess.run")
def test_verify_host_key_match(mock_run: Mock) -> None:
    """The server presents the same key we expect: verification passes."""
    server_key = _generate_rsa_public_key()
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel(_authorized_key(server_key))

    mock_run.return_value = Mock(
        stdout=_keyscan_output("ssh.example.com", server_key),
        stderr="",
        returncode=0,
    )

    result = manager._verify_host_key(tunnel)  # should not raise

    mock_run.assert_called_once()
    call_args = mock_run.call_args
    cmd = call_args[0][0]
    assert cmd[0] == "ssh-keyscan"
    assert "-p" in cmd
    assert "22" in cmd
    assert "ssh.example.com" in cmd
    # The parsed expected key bytes are returned.
    assert result is not None


@patch("superset.extensions.ssh.subprocess.run")
def test_verify_host_key_mismatch_raises(mock_run: Mock) -> None:
    """The server presents a different key than expected: verification fails."""
    expected_key = _generate_rsa_public_key()
    presented_key = _generate_rsa_public_key()
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel(_authorized_key(expected_key))

    mock_run.return_value = Mock(
        stdout=_keyscan_output("ssh.example.com", presented_key),
        stderr="",
        returncode=0,
    )

    with pytest.raises(SSHTunnelHostKeyVerificationError):
        manager._verify_host_key(tunnel)


@patch("superset.extensions.ssh.subprocess.run")
def test_verify_host_key_connect_failure_raises(mock_run: Mock) -> None:
    """A connection failure surfaces as a host-key verification error."""
    manager = _make_manager(strict=False)
    server_key = _generate_rsa_public_key()
    tunnel = _ssh_tunnel(_authorized_key(server_key))

    mock_run.side_effect = OSError("connection refused")

    with pytest.raises(SSHTunnelHostKeyVerificationError):
        manager._verify_host_key(tunnel)


def test_verify_host_key_unset_non_strict_skips() -> None:
    """Back-compat: no expected key + strict checking off => no verification at all."""
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel(None)

    assert manager._verify_host_key(tunnel) is None  # should not raise


def test_verify_host_key_unset_strict_raises() -> None:
    """Fail-closed: no expected key + strict checking on => reject."""
    manager = _make_manager(strict=True)
    tunnel = _ssh_tunnel(None)

    with pytest.raises(SSHTunnelHostKeyVerificationError):
        manager._verify_host_key(tunnel)


@patch("superset.extensions.ssh.subprocess.run")
def test_verify_host_key_match_ignores_comment_and_whitespace(
    mock_run: Mock,
) -> None:
    # The stored key may carry a trailing comment and extra whitespace.
    server_key = _generate_rsa_public_key()
    manager = _make_manager(strict=False)
    stored = f"  {_authorized_key(server_key)} user@host  "
    tunnel = _ssh_tunnel(stored)

    mock_run.return_value = Mock(
        stdout=_keyscan_output("ssh.example.com", server_key),
        stderr="",
        returncode=0,
    )

    manager._verify_host_key(tunnel)  # should not raise

    mock_run.assert_called_once()


def test_verify_host_key_invalid_expected_raises() -> None:
    # A malformed expected key is rejected before any network connection.
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel("not-a-valid-key")

    with pytest.raises(SSHTunnelHostKeyVerificationError):
        manager._verify_host_key(tunnel)


def test_verify_host_key_unknown_key_type_raises() -> None:
    """An unsupported key type is wrapped in the verification error, not leaked."""
    manager = _make_manager(strict=False)
    server_key = _generate_rsa_public_key()
    auth_key = _authorized_key(server_key)
    tunnel = _ssh_tunnel(f"ssh-bogus {auth_key.split()[1]}")

    with pytest.raises(SSHTunnelHostKeyVerificationError):
        manager._verify_host_key(tunnel)


@patch("superset.extensions.ssh.sshtunnel.open_tunnel")
@patch("superset.extensions.ssh.subprocess.run")
def test_create_tunnel_verifies_host_key(
    mock_run: Mock,
    mock_open_tunnel: Mock,
) -> None:
    """Pre-flight host key verification runs before the tunnel is opened."""
    server_key = _generate_rsa_public_key()
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel(_authorized_key(server_key))
    tunnel.username = "user"
    tunnel.password = None
    tunnel.private_key = None

    mock_run.return_value = Mock(
        stdout=_keyscan_output("ssh.example.com", server_key),
        stderr="",
        returncode=0,
    )

    manager.create_tunnel(tunnel, "postgresql://u:p@db:5432/ex")

    mock_run.assert_called_once()
    mock_open_tunnel.assert_called_once()


@patch("superset.extensions.ssh.sshtunnel.open_tunnel")
def test_create_tunnel_without_host_key_does_not_verify(
    mock_open_tunnel: Mock,
) -> None:
    # No expected key configured (non-strict): verification is skipped.
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel(None)
    tunnel.username = "user"
    tunnel.password = None
    tunnel.private_key = None

    manager.create_tunnel(tunnel, "postgresql://u:p@db:5432/ex")

    mock_open_tunnel.assert_called_once()


def test_ssh_tunnel_schema_round_trips_server_host_key() -> None:
    """The schema accepts and preserves the public host key field."""
    from superset.databases.schemas import DatabaseSSHTunnel

    server_key = _generate_rsa_public_key()
    authorized = _authorized_key(server_key)
    payload = {
        "server_address": "ssh.example.com",
        "server_port": 22,
        "username": "user",
        "password": "secret",
        "server_host_key": authorized,
    }
    loaded = DatabaseSSHTunnel().load(payload)
    assert loaded["server_host_key"] == authorized
