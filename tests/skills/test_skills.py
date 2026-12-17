"""Tests for src.skills.base.Skill and SkillRegistry."""

import pytest

from comet_agents.skills.base import Skill, SkillRegistry


@pytest.fixture(autouse=True)
def clean_registry():
    SkillRegistry.clear()
    yield
    SkillRegistry.clear()


def _skill(name="s", tools=None, instruction="") -> Skill:
    return Skill(name=name, description="desc", tools=tools or [], instruction=instruction)


class TestSkill:
    def test_fields_are_stored(self):
        s = Skill(name="my_skill", description="A skill", tools=["t1"], instruction="do X")
        assert s.name == "my_skill"
        assert s.description == "A skill"
        assert s.tools == ["t1"]
        assert s.instruction == "do X"

    def test_instruction_defaults_to_empty_string(self):
        s = Skill(name="s", description="d", tools=[])
        assert s.instruction == ""


class TestSkillRegistryRegisterGet:
    def test_register_and_get(self):
        skill = _skill("alpha")
        SkillRegistry.register(skill)
        assert SkillRegistry.get("alpha") is skill

    def test_register_returns_the_skill(self):
        skill = _skill("beta")
        assert SkillRegistry.register(skill) is skill

    def test_get_raises_for_unregistered_skill(self):
        with pytest.raises(KeyError, match="not registered"):
            SkillRegistry.get("unknown")

    def test_register_overwrites_existing_skill(self):
        SkillRegistry.register(_skill("s", tools=["old"]))
        new = Skill(name="s", description="d", tools=["new"])
        SkillRegistry.register(new)
        assert SkillRegistry.get("s").tools == ["new"]


class TestSkillRegistryList:
    def test_list_returns_all_registered_skills(self):
        s1 = _skill("s1")
        s2 = _skill("s2")
        SkillRegistry.register(s1)
        SkillRegistry.register(s2)
        listed = SkillRegistry.list()
        assert s1 in listed
        assert s2 in listed

    def test_list_names_returns_all_names(self):
        SkillRegistry.register(_skill("x"))
        SkillRegistry.register(_skill("y"))
        assert set(SkillRegistry.list_names()) == {"x", "y"}

    def test_list_empty_when_no_skills(self):
        assert SkillRegistry.list() == []

    def test_clear_empties_registry(self):
        SkillRegistry.register(_skill("to_clear"))
        SkillRegistry.clear()
        assert SkillRegistry.list() == []


class TestSkillRegistryDiscover:
    def test_discover_raises_for_nonexistent_package(self):
        with pytest.raises(ImportError, match="Cannot import package"):
            SkillRegistry.discover("no.such.package.xyz")

    def test_discover_raises_for_module_not_package(self):
        with pytest.raises(ValueError, match="is a module, not a package"):
            SkillRegistry.discover("comet_agents.agents.bus")

    def test_discover_returns_zero_for_empty_package(self):
        count = SkillRegistry.discover("comet_agents.skills")
        assert count == 0
