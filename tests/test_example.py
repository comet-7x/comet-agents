import comet_agents


def test_package_importable() -> None:
    """smoke test:包能被导入,覆盖率有数据可采。"""
    assert comet_agents.__version__
