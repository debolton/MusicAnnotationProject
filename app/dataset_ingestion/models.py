from pydantic import BaseModel,Field
class ObjectSelection(BaseModel):
    sample_ids:list[str]=Field(min_length=1,max_length=100)
