import src


def test_package_importable() -> None:
    """smoke test:包能被导入,覆盖率有数据可采。"""
    assert src.__version__
