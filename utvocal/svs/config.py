"""Small, strict recipes. A stopped run retains the original learning-rate schedule."""
from dataclasses import asdict,dataclass
import json
import math

from .adversarial import CriticConfig
from .wave import FilterConfig


@dataclass(frozen=True)
class ScoreConfig:
    width: int = 256
    depth: int = 8
    flow_depth: int = 4
    pitch_width: int = 96

    def __post_init__(self):
        for k in ("width","pitch_width"):
            n = getattr(self,k)
            if type(n)!=int or not 32<=n<=512 or n%16:
                raise ValueError("Invalid score model width")
        for k in ("depth","flow_depth"):
            if type(getattr(self,k))!=int or not 1<=getattr(self,k)<=16:
                raise ValueError("Invalid score model depth")


@dataclass(frozen=True)
class Schedule:
    steps: int
    batch: int
    frames: int
    lr: float
    warmup: int
    validate: int
    save: int
    panel: int

    def __post_init__(self):
        for k in ("steps","batch","frames","warmup","validate","save","panel"):
            if type(getattr(self,k))!=int or getattr(self,k)<1:
                raise ValueError("Invalid schedule "+k)
        if (not 32<=self.frames<=1024 or self.frames%4 or self.batch>256
                or self.warmup>=self.steps or self.save>self.validate or self.validate>self.steps
                or self.validate%self.save or type(self.lr) not in (float,int) or not 0.<self.lr<=.01):
            raise ValueError("Invalid training schedule")

    def rate(self,step):
        if not 1<=step<=self.steps:
            raise ValueError("Step out of bounds")
        if step<=self.warmup:
            return self.lr*step/self.warmup
        angle = (step-self.warmup)/(self.steps-self.warmup)*math.pi
        return self.lr*(.55+.45*math.cos(angle))


@dataclass(frozen=True)
class Recipe:
    name: str
    seed: int
    generator: FilterConfig
    critics: CriticConfig
    acoustic: ScoreConfig
    wave: Schedule
    score: Schedule
    critic_start: int
    critic_ramp: int

    def __post_init__(self):
        if (self.name not in ("fixture","rehearsal","pretrain")
                or type(self.seed)!=int or not 0<=self.seed<2**30
                or type(self.critic_start)!=int or not 1<=self.critic_start<=self.wave.steps
                or type(self.critic_ramp)!=int or not 1<=self.critic_ramp<=self.wave.steps):
            raise ValueError("Invalid training cohort or discriminator schedule")

    def as_dict(self):
        return json.loads(json.dumps(asdict(self),allow_nan=False))

    @classmethod
    def load(cls,path):
        return cls.parse(json.loads(path.read_text(encoding="utf8")))

    @classmethod
    def parse(cls,document):
        doc = dict(document)
        for k,kind in (("generator",FilterConfig),("critics",CriticConfig),("acoustic",ScoreConfig),
                       ("wave",Schedule),("score",Schedule)):
            doc[k] = kind(**doc[k])
        return cls(**doc)
