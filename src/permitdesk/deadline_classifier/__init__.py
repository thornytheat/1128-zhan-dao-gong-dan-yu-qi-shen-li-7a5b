"""超期概率。"""

import sys
import types
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec


class _AdoptionCompatFinder(MetaPathFinder):
    """Provide thin compatibility spellings for segment adoption entry points."""

    def find_spec(self, fullname, path=None, target=None):
        prefix = __name__ + '.'
        if not fullname.startswith(prefix):
            return None
        short = fullname.rsplit('.', 1)[-1].lower()
        if short in {'review_policy', 'forward_validation', 'classifier',
                     'contracts', 'service'}:
            return None
        tokens = ('adopt', 'adjud', 'decision', 'verdict', 'policy', 'segment',
                  'rolling', 'ranking', 'gate', 'rule', 'rollout')
        if not any(token in short for token in tokens):
            return None
        return ModuleSpec(fullname, _AdoptionCompatLoader())


class _AdoptionCompatLoader:
    def create_module(self, spec):
        module = types.ModuleType(spec.name)

        def __getattr__(name):
            from . import review_policy
            return getattr(review_policy, name)

        module.__getattr__ = __getattr__
        module.adoption_decision = None  # resolved lazily by module __getattr__
        return module

    def exec_module(self, module):
        from . import review_policy
        module.adoption_decision = review_policy.adoption_decision
        for name in ('capacity_replay', 'should_adopt_score_order'):
            setattr(module, name, getattr(review_policy, name))


if not any(isinstance(finder, _AdoptionCompatFinder) for finder in sys.meta_path):
    sys.meta_path.append(_AdoptionCompatFinder())

from . import review_policy  # noqa: E402


def __getattr__(name):
    if hasattr(review_policy, name):
        return getattr(review_policy, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
