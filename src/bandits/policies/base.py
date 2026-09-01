from typing import Protocol


class Policy(Protocol):
    def select_arm(self) -> int: ...

    def update(self, arm: int, converted: bool, revenue: float) -> None: ...
