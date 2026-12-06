from pydantic import BaseModel, Field, model_validator

class GatePolicy(BaseModel):
    minimum_map50_delta: float = Field(default=0.0, ge=-1, le=1)
    minimum_map50_95_delta: float = Field(default=0.0, ge=-1, le=1)
    maximum_recall_drop: float = Field(default=0.01, ge=0, le=1)
    maximum_precision_drop: float = Field(default=0.01, ge=0, le=1)
    maximum_per_source_map50_drop: float = Field(default=0.02, ge=0, le=1)
    require_all_sets: bool = True

class EvaluationRequest(BaseModel):
    challenger_run_id: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]{2,99}$')
    release_id: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]{2,99}$')
    imgsz: int = Field(default=640, ge=128, le=2048)
    batch: int = Field(default=-1, ge=-1, le=128)
    device: str = Field(default='auto', max_length=40)
    policy: GatePolicy = Field(default_factory=GatePolicy)

    @model_validator(mode='after')
    def validate_device(self):
        if self.device not in {'auto','cpu'} and not all(x.isdigit() for x in self.device.split(',')):
            raise ValueError('device must be auto, cpu, or GPU indexes such as 0 or 0,1')
        return self

class DecisionRequest(BaseModel):
    evaluation_id: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]{2,99}$')
    decision: str = Field(pattern=r'^(adopt|reject|hold)$')
    note: str = Field(min_length=2, max_length=2000)
