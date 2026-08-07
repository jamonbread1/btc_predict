import os
import sys

# 将工程根路径注入 python path，以支持全局加载模块
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.ui.dashboard import render_dashboard

if __name__ == "__main__":
    render_dashboard()
