"""Pydantic request schemas (validation of every API input)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ModelKey = Literal["logreg", "rf", "lgbm", "xgb", "mlp"]


class FSSOverrides(BaseModel):
    w_direction: float | None = Field(None, ge=0, le=1)
    w_effect: float | None = Field(None, ge=0, le=1)
    w_temporal: float | None = Field(None, ge=0, le=1)
    negligible_effect: float | None = Field(None, ge=0, le=0.5)
    shortcut_percentile: float | None = Field(None, ge=0, le=100)
    high_threshold: float | None = Field(None, ge=0, le=100)
    medium_threshold: float | None = Field(None, ge=0, le=100)

    def as_dict(self) -> dict:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class DebiasOverrides(BaseModel):
    fss_threshold: float | None = Field(None, ge=0, le=100)
    min_features: int | None = Field(None, ge=1, le=60)
    weight_power: float | None = Field(None, gt=0, le=5)

    def as_dict(self) -> dict:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class RunPipelineRequest(BaseModel):
    datasets: list[str] = Field(default_factory=lambda: ["phiusiil", "urlphish", "phishofe"], min_length=2)
    models: list[ModelKey] = Field(default_factory=lambda: ["logreg", "rf", "lgbm", "xgb", "mlp"], min_length=1)
    sample_size: int | None = Field(20000, ge=500, le=500000, description="Train-row cap per dataset (null = all)")
    test_cap: int | None = Field(60000, ge=500, le=500000)
    n_bootstrap: int = Field(200, ge=20, le=2000)
    attack_ks: list[int] = Field(default_factory=lambda: [3, 4, 5])
    include_weighting: bool = False
    fss_mode: Literal["leave_target_out", "global"] = "leave_target_out"
    run_shap: bool = True
    seed: int = Field(42, ge=0, le=2**31 - 1)
    fss: FSSOverrides = Field(default_factory=FSSOverrides)
    debias: DebiasOverrides = Field(default_factory=DebiasOverrides)
    model_params: dict[str, dict] = Field(default_factory=dict)
    name: str = Field("", max_length=120)

    @field_validator("attack_ks")
    @classmethod
    def _ks(cls, v):
        if not v or any(k < 1 or k > 10 for k in v):
            raise ValueError("attack_ks must contain values between 1 and 10")
        return sorted(set(v))


class ColumnMapping(BaseModel):
    url: str
    label: str
    phishing_value: str | int
    timestamp: str | None = None


class PredictRequest(BaseModel):
    url: str = Field(min_length=3, max_length=4000)


class DebiasAnalyzeRequest(BaseModel):
    datasets: list[str] | None = None
    fss: FSSOverrides = Field(default_factory=FSSOverrides)
    debias: DebiasOverrides = Field(default_factory=DebiasOverrides)
    method: Literal["mask", "weight"] = "mask"


class QuickTrainRequest(BaseModel):
    model: ModelKey = "rf"
    train_dataset: str
    mode: Literal["baseline", "debiased"] = "baseline"
    hyperparameters: dict = Field(default_factory=dict)
    sample_size: int | None = Field(20000, ge=500, le=500000)
    seed: int = 42


class CustomAttackRequest(BaseModel):
    train_dataset: str
    test_dataset: str
    features: list[str] = Field(min_length=1, max_length=10)
    sample_size: int | None = Field(20000, ge=500, le=500000)
    seed: int = 42

    @field_validator("test_dataset")
    @classmethod
    def _diff(cls, v, info):
        if info.data.get("train_dataset") == v:
            raise ValueError("train and test dataset must differ")
        return v


class CompareRequest(BaseModel):
    ids: list[str] = Field(min_length=2, max_length=10)
