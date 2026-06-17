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
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
)

from superset.commands.database.ssh_tunnel.exceptions import (
    SSHTunnelHostKeyVerificationError,
)
from superset.extensions.ssh import (
    _parse_authorized_key,
    SSHManager,
    SSHManagerFactory,
)


def _generate_rsa_key() -> rsa.RSAPrivateKey:
    """Generate an RSA private key for testing."""
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _authorized_key_from_rsa(private_key: rsa.RSAPrivateKey) -> str:
    """Render an RSA key in authorized-key form."""
    public_key = private_key.public_key()
    ssh_bytes = public_key.public_bytes(
        encoding=Encoding.OpenSSH,
        format=PublicFormat.OpenSSH,
    )
    return ssh_bytes.decode()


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
    from superset.extensions import ssh as ssh_module

    assert ssh_module.TUNNEL_TIMEOUT == 123.0
    assert ssh_module.SSH_TIMEOUT == 321.0


@patch("superset.extensions.ssh.subprocess.run")
def test_verify_host_key_match(mock_subprocess_run: Mock) -> None:
    """The server presents the same key we expect: verification passes."""
    key = _generate_rsa_key()
    authorized = _authorized_key_from_rsa(key)
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel(authorized)

    # Parse the expected key to construct ssh-keyscan output
    key_type, key_b64 = authorized.split()[0], authorized.split()[1]
    mock_subprocess_run.return_value = Mock(
        returncode=0,
        stdout=f"ssh.example.com {key_type} {key_b64}\n",
        stderr="",
    )

    result = manager._verify_host_key(tunnel)
    assert result == authorized.strip()
    mock_subprocess_run.assert_called_once()


@patch("superset.extensions.ssh.subprocess.run")
def test_verify_host_key_mismatch_raises(mock_subprocess_run: Mock) -> None:
    """The server presents a different key than expected: verification fails."""
    expected_key = _generate_rsa_key()
    presented_key = _generate_rsa_key()
    expected_authorized = _authorized_key_from_rsa(expected_key)
    presented_authorized = _authorized_key_from_rsa(presented_key)
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel(expected_authorized)

    key_type, key_b64 = presented_authorized.split()[0], presented_authorized.split()[1]
    mock_subprocess_run.return_value = Mock(
        returncode=0,
        stdout=f"ssh.example.com {key_type} {key_b64}\n",
        stderr="",
    )

    with pytest.raises(SSHTunnelHostKeyVerificationError):
        manager._verify_host_key(tunnel)


@patch("superset.extensions.ssh.subprocess.run")
def test_verify_host_key_connect_failure_raises(mock_subprocess_run: Mock) -> None:
    """A connection failure surfaces as a host-key verification error."""
    manager = _make_manager(strict=False)
    key = _generate_rsa_key()
    authorized = _authorized_key_from_rsa(key)
    tunnel = _ssh_tunnel(authorized)

    mock_subprocess_run.side_effect = OSError("connection refused")

    with pytest.raises(SSHTunnelHostKeyVerificationError):
        manager._verify_host_key(tunnel)


def test_verify_host_key_unset_non_strict_skips() -> None:
    """Back-compat: no expected key + strict checking off => no verification at all."""
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel(None)

    assert manager._verify_host_key(tunnel) is None


def test_verify_host_key_unset_strict_raises() -> None:
    """Fail-closed: no expected key + strict checking on => reject."""
    manager = _make_manager(strict=True)
    tunnel = _ssh_tunnel(None)

    with pytest.raises(SSHTunnelHostKeyVerificationError):
        manager._verify_host_key(tunnel)


@patch("superset.extensions.ssh.subprocess.run")
def test_verify_host_key_match_ignores_comment_and_whitespace(
    mock_subprocess_run: Mock,
) -> None:
    """Verification succeeds even with extra whitespace/comment in stored key."""
    key = _generate_rsa_key()
    authorized = _authorized_key_from_rsa(key)
    stored = f"  {authorized} user@host  "
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel(stored)

    key_type, key_b64 = authorized.split()[0], authorized.split()[1]
    mock_subprocess_run.return_value = Mock(
        returncode=0,
        stdout=f"ssh.example.com {key_type} {key_b64}\n",
        stderr="",
    )

    result = manager._verify_host_key(tunnel)
    assert result is not None


def test_verify_host_key_invalid_expected_raises() -> None:
    """A malformed expected key is rejected before any network connection."""
    manager = _make_manager(strict=False)
    tunnel = _ssh_tunnel("not-a-valid-key")

    with pytest.raises(SSHTunnelHostKeyVerificationError):
        manager._verify_host_key(tunnel)


def test_verify_host_key_unknown_key_type_raises() -> None:
    """An unsupported key type is wrapped in the verification error."""
    manager = _make_manager(strict=False)
    key = _generate_rsa_key()
    authorized = _authorized_key_from_rsa(key)
    # Replace the key type with a bogus one
    _, key_b64 = authorized.split()[0], authorized.split()[1]
    bogus_authorized = f"ssh-bogus {key_b64}"
    tunnel = _ssh_tunnel(bogus_authorized)

    # _parse_authorized_key will succeed (it just decodes base64), but
    # the key type won't match any server output
    with patch("superset.extensions.ssh.subprocess.run") as mock_run:
        mock_run.return_value = Mock(
            returncode=0,
            stdout=f"ssh.example.com ssh-rsa {key_b64}\n",
            stderr="",
        )
        with pytest.raises(SSHTunnelHostKeyVerificationError):
            manager._verify_host_key(tunnel)


@patch("superset.extensions.ssh.SubprocessSSHTunnel.__enter__")
@patch("superset.extensions.ssh.subprocess.run")
def test_create_tunnel_pins_verified_host_key(
    mock_subprocess_run: Mock,
    mock_tunnel_enter: Mock,
) -> None:
    """A verified expected key is passed to the SubprocessSSHTunnel."""
    key = _generate_rsa_key()
    authorized = _authorized_key_from_rsa(key)
    manager = _make_manager(strict=False)
    tunnel_model = _ssh_tunnel(authorized)
    tunnel_model.username = "user"
    tunnel_model.password = None
    tunnel_model.private_key = None
    tunnel_model.private_key_password = None

    key_type, key_b64 = authorized.split()[0], authorized.split()[1]
    mock_subprocess_run.return_value = Mock(
        returncode=0,
        stdout=f"ssh.example.com {key_type} {key_b64}\n",
        stderr="",
    )

    result = manager.create_tunnel(tunnel_model, "postgresql://u:p@db:5432/ex")
    assert result._expected_host_key == authorized.strip()


@patch("superset.extensions.ssh.SubprocessSSHTunnel.__enter__")
def test_create_tunnel_without_host_key_does_not_pin(
    mock_tunnel_enter: Mock,
) -> None:
    """No expected key configured (non-strict): nothing is pinned."""
    manager = _make_manager(strict=False)
    tunnel_model = _ssh_tunnel(None)
    tunnel_model.username = "user"
    tunnel_model.password = None
    tunnel_model.private_key = None
    tunnel_model.private_key_password = None

    result = manager.create_tunnel(tunnel_model, "postgresql://u:p@db:5432/ex")
    assert result._expected_host_key is None


def test_ssh_tunnel_schema_round_trips_server_host_key() -> None:
    """The schema accepts and preserves the public host key field."""
    from superset.databases.schemas import DatabaseSSHTunnel

    key = _generate_rsa_key()
    authorized = _authorized_key_from_rsa(key)
    payload = {
        "server_address": "ssh.example.com",
        "server_port": 22,
        "username": "user",
        "password": "secret",
        "server_host_key": authorized,
    }
    loaded = DatabaseSSHTunnel().load(payload)
    assert loaded["server_host_key"] == authorized


def test_parse_authorized_key_valid() -> None:
    """A valid authorized key string is parsed correctly."""
    key = _generate_rsa_key()
    authorized = _authorized_key_from_rsa(key)
    key_type, key_bytes = _parse_authorized_key(authorized)
    assert key_type == "ssh-rsa"
    assert len(key_bytes) > 0


def test_parse_authorized_key_invalid() -> None:
    """An invalid key string raises ValueError."""
    with pytest.raises(ValueError, match="ssh-<type>"):
        _parse_authorized_key("single-field-only")
