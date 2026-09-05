"""
web package —— Flask 前端层。

将原 G:\\project\\flask_page 集成进本工程：
    - 替换 mock_data 为真实 backend（main_controller / reader / coder）
    - 新增 PDF 上传 endpoint
    - 支持 per-user 存储路径（管理员可改，普通用户只读）
    - 用户名/密码管理（JSON 持久化）

启动方式：
    python web/app.py
或：
    flask --app web.app run
"""
