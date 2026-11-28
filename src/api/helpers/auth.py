"""Authentication and role checks for every protected route.

In the cloud the service only accepts traffic through Identity-Aware Proxy, and
IAP signs each request with a JWT. That JWT is verified here on every request
(signature, issuer and audience), never trusted from a plain header: a request
that reached the container some other way carries no valid signature.
The verified email is then mapped to a role from the ``ACCESS_ROLES`` allowlist.
"""

import hashlib
import json
from collections.abc import Callable
from enum import Enum

from fastapi import Header, HTTPException, Request
from google.auth.exceptions import GoogleAuthError
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token
from loguru import logger
from starlette.status import HTTP_401_UNAUTHORIZED, HTTP_403_FORBIDDEN

from src.conf import Configuration
from src.utils.dependencies import resolve

IAP_JWT_HEADER = "x-goog-iap-jwt-assertion"
IAP_CERTS_URL = "https://www.gstatic.com/iap/verify/public_key"
IAP_ISSUER = "https://cloud.google.com/iap"
LOCAL_IDENTITY = "local-developer"


class Role(str, Enum):
    SOCIAL_WORKER = "social_worker"
    ANALYST = "analyst"


# Which roles may use each capability; analysts inherit everything social workers can do
ROLE_GRANTS: dict[Role, set[Role]] = {
    Role.SOCIAL_WORKER: {Role.SOCIAL_WORKER, Role.ANALYST},
    Role.ANALYST: {Role.ANALYST},
}


class Identity:
    def __init__(self, subject: str, role: Role):
        self.subject = subject
        self.role = role


def parse_access_roles(raw: str) -> dict[str, Role]:
    """The email -> role allowlist; unknown roles are rejected at startup.

    Raises:
        ValueError: If the JSON is malformed or names an unknown role.
    """
    try:
        entries = json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError("ACCESS_ROLES must be a JSON object of email -> role") from exc
    if not isinstance(entries, dict):
        raise ValueError("ACCESS_ROLES must be a JSON object of email -> role")
    return {str(email).strip().lower(): Role(role) for email, role in entries.items()}


def verify_iap_jwt(token: str, audience: str) -> str:
    """The email of a valid IAP-signed JWT.

    Raises:
        HTTPException: 401 if the token is missing, forged, expired or for another audience.
    """
    try:
        claims = id_token.verify_token(token, google_requests.Request(), audience=audience, certs_url=IAP_CERTS_URL)
    except (ValueError, GoogleAuthError) as exc:
        logger.warning("Rejected IAP token: {}", type(exc).__name__)
        raise HTTPException(status_code=HTTP_401_UNAUTHORIZED) from exc
    if claims.get("iss") != IAP_ISSUER or not claims.get("email"):
        raise HTTPException(status_code=HTTP_401_UNAUTHORIZED)
    return str(claims["email"]).lower()


def current_identity(request: Request, iap_jwt: str | None = Header(default=None, alias=IAP_JWT_HEADER)) -> Identity:
    """Resolve and authorize the caller; stored on the request for rate limiting."""
    configuration = resolve(Configuration)
    if configuration.ENVIRONMENT == "local":
        # No IAP in front of a local server; never reachable in staging or production
        identity = Identity(LOCAL_IDENTITY, Role.ANALYST)
    else:
        if not iap_jwt:
            raise HTTPException(status_code=HTTP_401_UNAUTHORIZED)
        email = verify_iap_jwt(iap_jwt, configuration.IAP_AUDIENCE or "")
        role = parse_access_roles(configuration.ACCESS_ROLES).get(email)
        if role is None:
            raise HTTPException(status_code=HTTP_403_FORBIDDEN)
        # Logs carry an opaque subject, not the email
        identity = Identity(f"user:{hashlib.sha256(email.encode()).hexdigest()[:12]}", role)
    request.state.identity = identity
    return identity


def require_role(required: Role) -> Callable[[Request, str | None], Identity]:
    """FastAPI dependency: the caller must hold a role granted ``required``."""

    def dependency(request: Request, iap_jwt: str | None = Header(default=None, alias=IAP_JWT_HEADER)) -> Identity:
        identity = current_identity(request, iap_jwt)
        if identity.role not in ROLE_GRANTS[required]:
            raise HTTPException(status_code=HTTP_403_FORBIDDEN)
        return identity

    return dependency
