# -*- coding: utf-8 -*-
"""pytest 风格测试包（与 tests/ 并存，原始 unittest 不动）。

运行方式::

    # 跑全部
    PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 -m pytest tests_pytest/ -v

    # 跑单个文件
    ... -m pytest tests_pytest/test_router.py -v

    # 跑单个用例
    ... -m pytest tests_pytest/test_router.py::TestRouteDecision::test_route_a_layer3 -v

    # 跑并显示 print
    ... -m pytest tests_pytest/ -v -s
"""
