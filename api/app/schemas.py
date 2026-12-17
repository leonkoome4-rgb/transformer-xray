from pydantic import BaseModel, Field


class ScanRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500, examples=["The cat sat on the mat because it was tired."])


class Guess(BaseModel):
    token: str
    score: float


class MaskGuesses(BaseModel):
    position: int
    guesses: list[Guess]


class ScanResponse(BaseModel):
    model: str
    tokens: list[str]
    special: list[bool] = Field(description="True for tokens like [CLS] and [SEP]")
    num_layers: int
    num_heads: int
    attention: list[list[list[list[float]]]] = Field(description="[layer][head][from_token][to_token]")
    embeddings: list[list[list[float]]] = Field(description="[layer][token] -> [x, y]; layer 0 is before any attention")
    masks: list[MaskGuesses]
    truncated: bool


class Health(BaseModel):
    status: str
    model: str
    detail: str | None = None
