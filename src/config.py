import os
import yaml
from pathlib import Path
from typing import Dict, Any


class ConfigManager:
    """
    配置管理类，负责加载、合并和更新 config.yaml 中的全部超参数与业务参数
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config_path = Path(config_path)
        self.config_data = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            raise FileNotFoundError(f"未找到配置文件: {self.config_path}")
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def get(self, key: str, default: Any = None) -> Any:
        return self.config_data.get(key, default)

    def get_section(self, section: str) -> Dict[str, Any]:
        return self.config_data.get(section, {})

    def update(self, section: str, key: str, value: Any):
        if section not in self.config_data:
            self.config_data[section] = {}
        self.config_data[section][key] = value

    def save(self, output_path: str = None):
        target_path = output_path if output_path else self.config_path
        with open(target_path, "w", encoding="utf-8") as f:
            yaml.dump(self.config_data, f, allow_unicode=True, sort_keys=False)


# 全局默认加载对象
def get_config(config_path: str = "config/config.yaml") -> ConfigManager:
    return ConfigManager(config_path)
