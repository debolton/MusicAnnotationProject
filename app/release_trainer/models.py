from pydantic import BaseModel, Field, model_validator

class ReleaseBuildRequest(BaseModel):
    release_id: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]{2,99}$')
    validation_percent: int = Field(default=20, ge=5, le=40)
    seed: int = Field(default=20261201, ge=0, le=2_147_483_647)
    note: str = Field(default='', max_length=2000)

class TrainingRequest(BaseModel):
    release_id: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]{2,99}$')
    strategy: str = Field(default='refresh_incumbent', pattern=r'^(refresh_incumbent|architecture_experiment)$')
    foundation_checkpoint: str | None = Field(default=None, max_length=300)
    architecture_label: str | None = Field(default=None, max_length=100)
    epochs: int = Field(default=100, ge=1, le=300)
    imgsz: int = Field(default=640, ge=128, le=2048)
    batch: int = Field(default=16, ge=-1, le=128)
    device: str = Field(default='auto', max_length=40)
    patience: int = Field(default=30, ge=0, le=300)
    workers: int = Field(default=4, ge=0, le=32)

    @model_validator(mode='after')
    def validate_training_contract(self):
        if self.patience > self.epochs:
            raise ValueError('patience cannot exceed epochs')
        if self.device not in {'auto', 'cpu'} and not all(x.isdigit() for x in self.device.split(',')):
            raise ValueError('device must be auto, cpu, or GPU indexes such as 0 or 0,1')
        if self.strategy == 'architecture_experiment':
            checkpoint = (self.foundation_checkpoint or '').strip()
            if not checkpoint:
                raise ValueError('architecture experiments require a foundation checkpoint')
            if not checkpoint.endswith('.pt'):
                raise ValueError('foundation checkpoint must be an Ultralytics .pt checkpoint')
            if '/' in checkpoint or '\\' in checkpoint:
                raise ValueError('foundation checkpoint must be an Ultralytics model name, not an arbitrary filesystem path')
            self.foundation_checkpoint = checkpoint
            self.architecture_label = (self.architecture_label or checkpoint.removesuffix('.pt')).strip()
        else:
            self.foundation_checkpoint = None
            self.architecture_label = 'frozen-incumbent'
        return self
