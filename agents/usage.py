"""Per-run provider token accounting with optional configured USD rates."""

from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import math

from langchain_core.callbacks import BaseCallbackHandler


@dataclass(frozen=True)
class Pricing:
    input_usd_per_million: float
    output_usd_per_million: float
    cached_input_usd_per_million: float | None = None

    @classmethod
    def parse(cls, section):
        if section is None:
            return None
        fields = {'input_usd_per_million', 'output_usd_per_million'}
        optional = 'cached_input_usd_per_million'
        if (not isinstance(section, dict) or not fields <= section.keys()
                or section.keys() - fields - {optional}
                or any(type(value) not in (int, float) or not 0 <= value or not math.isfinite(value)
                       for value in section.values())):
            raise ValueError('pricing requires nonnegative input and output USD rates per million tokens')
        return cls(**section)


ACTIVE_USAGE = ContextVar('mesh_repair_usage', default=None)


class RequestUsage(BaseCallbackHandler):
    """Attach one provider request to the graph's run-local ledger."""

    def __init__(self, ledger, role, config):
        self.ledger = ledger
        self.role = role
        self.config = config
        self.recorded = False

    def capture(self, message=None):
        self.ledger.record(self.role, self.config, message)
        self.recorded = True

    def on_llm_end(self, response, **kwargs):
        generation = next((item for batch in response.generations for item in batch), None)
        self.capture(getattr(generation, 'message', None))

    def on_llm_error(self, error, **kwargs):
        self.capture()


def token_count(value):
    return value if type(value) is int and value >= 0 else None


class ModelUsage:
    def __init__(self):
        self.calls = []

    def record(self, role, config, message=None):
        usage = (getattr(message, 'usage_metadata', None) or {})
        provider = (getattr(message, 'response_metadata', None) or {}).get('token_usage') or {}
        inputs = token_count(usage.get('input_tokens', provider.get('prompt_tokens')))
        outputs = token_count(usage.get('output_tokens', provider.get('completion_tokens')))
        cached = token_count((usage.get('input_token_details') or {}).get(
            'cache_read', (provider.get('prompt_tokens_details') or {}).get('cached_tokens')))
        reasoning = token_count((usage.get('output_token_details') or {}).get(
            'reasoning', (provider.get('completion_tokens_details') or {}).get('reasoning_tokens')))
        complete = inputs is not None and outputs is not None
        cached = min(cached, inputs) if cached is not None and inputs is not None else None
        cost = None
        pricing = config.pricing
        if complete and pricing is not None:
            # If the provider omits the cache breakdown, bill all input at the standard rate.
            discount = cached or 0
            standard = Decimal(str(pricing.input_usd_per_million))
            hit_rate = pricing.cached_input_usd_per_million
            cost = ((inputs - discount) * standard + discount * (standard if hit_rate is None else Decimal(str(hit_rate)))
                    + outputs * Decimal(str(pricing.output_usd_per_million))) / 1_000_000
        self.calls.append(dict(role=role, model=config.model, response_received=message is not None,
                               usage_reported=complete, input_tokens=inputs, output_tokens=outputs,
                               cached_input_tokens=cached, reasoning_tokens=reasoning, cost_usd=cost))

    @staticmethod
    def _money(value):
        return float(value.quantize(Decimal('0.000000000001'), rounding=ROUND_HALF_UP))

    def _totals(self, calls):
        tokens = {key: sum(call[key] or 0 for call in calls)
                  for key in ('input_tokens', 'output_tokens', 'cached_input_tokens', 'reasoning_tokens')}
        reported = sum(call['usage_reported'] for call in calls)
        priced = [call['cost_usd'] for call in calls if call['cost_usd'] is not None]
        known_cost = self._money(sum(priced, Decimal(0)))
        return dict(**tokens, total_tokens=tokens['input_tokens'] + tokens['output_tokens'],
                    calls=len(calls), usage_reported_calls=reported, unreported_calls=len(calls) - reported,
                    priced_calls=len(priced), known_cost_usd=known_cost,
                    cost_usd=known_cost if len(priced) == len(calls) else None)

    def report(self):
        return {**self._totals(self.calls), 'by_role': {
            role: self._totals([call for call in self.calls if call['role'] == role])
            for role in ('planner', 'executor')
        }, 'requests': [dict(call, cost_usd=self._money(call['cost_usd']) if call['cost_usd'] is not None else None)
                        for call in self.calls]}
