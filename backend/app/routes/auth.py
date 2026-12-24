"""Authentication routes for the Researcher/Admin Studio."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from ..core.auth import create_token, require_admin, verify_credentials

router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


@router.post("/login")
def login(req: LoginRequest):
    if not verify_credentials(req.username, req.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )
    token, exp = create_token(req.username.strip())
    return {
        "access_token": token,
        "token_type": "bearer",
        "username": req.username.strip(),
        "role": "researcher",
        "expires_at": exp,
    }


@router.get("/me")
def me(user: dict = Depends(require_admin)):
    return {"authenticated": True, "username": user["sub"], "role": user["role"], "expires_at": user["exp"]}
