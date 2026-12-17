from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Any, ClassVar


@dataclass
class Skill:
    name: str
    description: str
    tools: list[Any]  # FunctionTool instances from camel
    instruction: str = ""  # appended to agent system_message


class SkillRegistry:
    """
    Global skill registry. Skills are auto-discovered from packages via
    discover(), or registered manually via register().
    """

    _skills: ClassVar[dict[str, Skill]] = {}

    @classmethod
    def register(cls, skill: Skill) -> Skill:
        """Manually register a skill. Returns the skill for use as an expression."""
        cls._skills[skill.name] = skill
        return skill

    @classmethod
    def get(cls, name: str) -> Skill:
        if name not in cls._skills:
            raise KeyError(f"Skill '{name}' not registered. Available: {list(cls._skills)}")
        return cls._skills[name]

    @classmethod
    def list(cls) -> list[Skill]:
        return list(cls._skills.values())

    @classmethod
    def list_names(cls) -> list[str]:
        return list(cls._skills.keys())

    @classmethod
    def discover(cls, package: str) -> int:
        """
        Scan every module inside `package`, find Skill instances at module
        level, and register them automatically.

        Returns the number of newly registered skills.

        Usage:
            SkillRegistry.discover("agent.skills.hr")   # HR skills only
            SkillRegistry.discover("agent.skills")       # all skills
        """
        try:
            pkg = importlib.import_module(package)
        except ImportError as e:
            raise ImportError(f"Cannot import package '{package}': {e}") from e

        if not hasattr(pkg, "__path__"):
            raise ValueError(f"'{package}' is a module, not a package. Pass a package name.")

        count = 0
        for _, module_name, _ in pkgutil.walk_packages(
            path=pkg.__path__,
            prefix=package + ".",
            onerror=lambda _name: None,
        ):
            try:
                module = importlib.import_module(module_name)
            except ImportError:
                continue

            for attr_name in dir(module):
                try:
                    obj = getattr(module, attr_name)
                except AttributeError:
                    continue
                if isinstance(obj, Skill) and obj.name not in cls._skills:
                    cls._skills[obj.name] = obj
                    count += 1

        return count

    @classmethod
    def clear(cls) -> None:
        """Remove all registered skills. Intended for test isolation."""
        cls._skills.clear()
