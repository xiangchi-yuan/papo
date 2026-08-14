from .calculator_env import CalculatorEnv
from .code_executor_env import CodeExecutorEnv
from .counting_env import CountingEnv
from .datetime_env import DateTimeEnv
from .decoding_env import DecodingEnv
from .game_rule_env import GameRuleEnv
from .hash_env import HashEnv
from .historical_year_env import HistoricalYearEnv
from .list_manipulation_env import ListManipulationEnv
from .matrix_env import MatrixEnv
from .prime_env import PrimeEnv
from .regex_match_env import RegexMatchEnv
from .retriever_env import RetrieverEnv
from .schedule_env import ScheduleEnv
from .statistics_env import StatisticsEnv

ENV_REGISTRY = {
    "CalculatorEnv": CalculatorEnv,
    "RetrieverEnv": RetrieverEnv,
    "ListManipulationEnv": ListManipulationEnv,
    "StatisticsEnv": StatisticsEnv,
    "CountingEnv": CountingEnv,
    "MatrixEnv": MatrixEnv,
    "PrimeEnv": PrimeEnv,
    "HistoricalYearEnv": HistoricalYearEnv,
    "GameRuleEnv": GameRuleEnv,
    "HashEnv": HashEnv,
    "DecodingEnv": DecodingEnv,
    "DateTimeEnv": DateTimeEnv,
    "CodeExecutorEnv": CodeExecutorEnv,
    "ScheduleEnv": ScheduleEnv,
    "RegexMatchEnv": RegexMatchEnv,
}
