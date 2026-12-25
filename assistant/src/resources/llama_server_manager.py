"""Native llama.cpp preset router."""
import os
from pathlib import Path

from resources.model_catalog import read_models
from resources.router_process import RouterProcess, executable


class LlamaRouterManager(RouterProcess):
    name = "llama"

    def __init__(self, root=None, config=None):
        if root is None or config is None:
            root = Path(os.environ["LLAMA_DIR"]).expanduser().resolve()
            config = Path(os.environ["LLAMA_CONFIG"]).expanduser().resolve()
        super().__init__(root, config)
        self.cwd = None  # Preserve the working directory used for relative INI paths.
        self.lib_dir = str(root / "build" / "bin")
        self.server_path = executable(Path(self.lib_dir) / "llama-server")
        self.aliases = read_models(config)

    def environment(self):
        env = super().environment()
        env["CUDA_VISIBLE_DEVICES"] = env.get("LLAMA_CUDA_VISIBLE_DEVICES", "0,1,2,3")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (self.lib_dir, env.get("LD_LIBRARY_PATH"))))
        return env

    def start(self):
        self._launch([self.server_path, "--models-preset", self.models_preset, "--models-max", "1"])
