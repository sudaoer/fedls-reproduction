from dataclasses import asdict, dataclass

DATASETS = ("cifar10", "fashion-mnist", "svhn")
RATES = (10, 12, 14, 15)
METHODS = ("fedls", "baseline")
SEED = 3407
ROUNDS = 10_000
CLIENTS = 100
BATCH_SIZE = 16


@dataclass(frozen=True, slots=True)
class Case:
    dataset: str
    method: str
    rate: int
    v: float = 1.0
    w: float = 1.0
    seed: int = SEED
    rounds: int = ROUNDS

    @property
    def id(self) -> str:
        prefix = f"{self.dataset}-l{self.rate}-{self.method}"
        if self.method == "fedls" and (self.v, self.w) != (1, 1):
            return f"{prefix}-v{self.v:g}-w{self.w:g}"
        return prefix

    @property
    def learning_rate(self) -> float:
        return 0.05 if self.dataset == "svhn" else 0.1

    def as_record(self) -> dict[str, str | int | float]:
        return {"id": self.id, **asdict(self)}


def cases() -> tuple[Case, ...]:
    main = tuple(
        Case(dataset, method, rate)
        for dataset in DATASETS
        for rate in RATES
        for method in METHODS
    )
    v_sweep = tuple(Case("cifar10", "fedls", 12, v=v) for v in (0.5, 2.0, 5.0))
    w_sweep = tuple(Case("cifar10", "fedls", 12, w=w) for w in (0.1, 0.5, 2.0))
    return main + v_sweep + w_sweep
