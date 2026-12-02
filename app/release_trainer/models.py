from pydantic import BaseModel, Field, model_validator

class ReleaseBuildRequest(BaseModel):
    release_id: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]{2,99}$')
    validation_percent: int = Field(default=20, ge=5, le=40)
    seed: int = Field(default=20261201, ge=0, le=2_147_483_647)
    note: str = Field(default='', max_length=2000)

class TrainingRequest(BaseModel):
    release_id: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]{2,99}$')
    epochs: int = Field(default=100, ge=1, le=300)
    imgsz: int = Field(default=640, ge=128, le=2048)
    batch: int = Field(default=16, ge=1, le=128)
    device: str = Field(default='auto', max_length=40)
    patience: int = Field(default=30, ge=0, le=300)
    workers: int = Field(default=4, ge=0, le=32)

    @model_validator(mode='after')
    def check(self):
        if self.patience > self.epochs:
            raise ValueError('patience cannot exceed epochs')
        if self.device not in {'auto','cpu'} and not all(x.isdigit() for x in self.device.split(',')):
            raise ValueError('device must be auto, cpu, or GPU indexes such as 0 or 0,1')
        return self
