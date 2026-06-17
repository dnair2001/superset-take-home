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

import asyncssh
import pytest

from superset.commands.database.ssh_tunnel.exceptions import (
    SSHTunnelHostKeyVerificationError,
)
from superset.extensions.ssh import (
    _parse_authorized_key,
    SSHManager,
    SSHManagerFactory,
)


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


def _generate_rsa_key() -> asyncssh.SSHKey:
    """Generate an RSA key pair for testing."""
    return asyncssh.generate_private_key("ssh-rsa", 2048)


def _authorized_key(key: asyncssh.SSHKey) -> str:
    """Render an asyncssh key in authorized-key (``"<type> <base64>"``) form."""
    pub = key.convert_to_public()
    exported = pub.export_public_key("openssh").decode().strip()
    # openssh format: "<type> <base64> [comment]"
    parts = exported.split()
    return f"{parts[0]} {parts[1]}"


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
    assert factory.instance.tunnel_timeout == 123.0
    assert factory.instance.ssh_timeout == 321.0


def test_get_known_hosts_with_valid_key() -> None:
    """When a valid expected key is configured, _get_known_hosts returns a tuple."""
    server_key = _generate_rsa_key()
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel(_authorized_key(server_key))

    result = manager._get_known_hosts(tunnel)

    assert result is not None
    host_keys, host_certs, ca_keys = result
    assert len(host_keys) == 1
    assert host_certs == []
    assert ca_keys == []


def test_get_known_hosts_unset_non_strict_returns_none() -> None:
    """Back-compat: no expected key + strict checking off => no verification."""
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel(None)

    assert manager._get_known_hosts(tunnel) is None


def test_get_known_hosts_unset_strict_raises() -> None:
    """Fail-closed: no expected key + strict checking on => reject."""
    manager = _make_manager(strict=True)
    tunnel = _ssh_tunnel(None)

    with pytest.raises(SSHTunnelHostKeyVerificationError):
        manager._get_known_hosts(tunnel)


def test_get_known_hosts_ignores_comment_and_whitespace() -> None:
    """Whitespace and comments in the stored key are stripped before parsing."""
    server_key = _generate_rsa_key()
    manager = _make_manager(strict=False)
    stored = f"  {_authorized_key(server_key)} user@host  "
    tunnel = _ssh_tunnel(stored)

    result = manager._get_known_hosts(tunnel)

    assert result is not None
    host_keys, _, _ = result
    assert len(host_keys) == 1


def test_get_known_hosts_invalid_expected_raises() -> None:
    """A malformed expected key is rejected."""
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel("not-a-valid-key")

    with pytest.raises(SSHTunnelHostKeyVerificationError):
        manager._get_known_hosts(tunnel)


def test_get_known_hosts_unknown_key_type_raises() -> None:
    """An unsupported key type is wrapped in the verification error."""
    manager = _make_manager(strict=False)
    server_key = _generate_rsa_key()
    pub = server_key.convert_to_public()
    exported = pub.export_public_key("openssh").decode().strip()
    parts = exported.split()
    tunnel = _ssh_tunnel(f"ssh-bogus {parts[1]}")

    with pytest.raises(SSHTunnelHostKeyVerificationError):
        manager._get_known_hosts(tunnel)


@patch("superset.extensions.ssh._SSHTunnelContextManager.__enter__")
def test_create_tunnel_passes_known_hosts(mock_enter: Mock) -> None:
    """When an expected host key is configured, it is passed to the tunnel."""
    server_key = _generate_rsa_key()
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel(_authorized_key(server_key))
    tunnel.username = "user"
    tunnel.password = None
    tunnel.private_key = None

    mock_enter.return_value = Mock(
        local_bind_address=("127.0.0.1", 12345),
        local_bind_port=12345,
    )

    ctx = manager.create_tunnel(tunnel, "postgresql://u:p@db:5432/ex")
    assert ctx._conn_kwargs["known_hosts"] is not None
    host_keys, _, _ = ctx._conn_kwargs["known_hosts"]
    assert len(host_keys) == 1


def test_create_tunnel_without_host_key_passes_none() -> None:
    """No expected key configured (non-strict): known_hosts is None."""
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel(None)
    tunnel.username = "user"
    tunnel.password = None
    tunnel.private_key = None

    ctx = manager.create_tunnel(tunnel, "postgresql://u:p@db:5432/ex")
    assert ctx._conn_kwargs["known_hosts"] is None


def test_parse_authorized_key_round_trip() -> None:
    """_parse_authorized_key correctly parses an RSA key in authorized-key form."""
    key = _generate_rsa_key()
    authorized = _authorized_key(key)

    parsed = _parse_authorized_key(authorized)
    assert parsed is not None


def test_parse_authorized_key_rejects_empty() -> None:
    """Empty/short strings are rejected."""
    with pytest.raises(ValueError, match="ssh-<type>"):
        _parse_authorized_key("")

    with pytest.raises(ValueError, match="ssh-<type>"):
        _parse_authorized_key("only-one-field")


def test_ssh_tunnel_schema_round_trips_server_host_key() -> None:
    """The schema accepts and preserves the public host key field."""
    from superset.databases.schemas import DatabaseSSHTunnel

    server_key = _generate_rsa_key()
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
